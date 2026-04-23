"""Agent 3 — CompetitorBenchmarker.

Discovers competitors from Google Maps (carousel or search fallback),
scrapes + extracts topics sequentially, then computes gap table.
"""

from __future__ import annotations

import asyncio
import re
import sys
from urllib.parse import quote_plus

from playwright.async_api import TimeoutError as PlaywrightTimeout
from playwright.async_api import async_playwright
from rich import print as rprint

from pulseiq.models.schemas import (
    AnnotatedReview,
    BusinessProfile,
    CompetitorGap,
    CompetitorInput,
    CompetitorOutput,
    Platform,
    ScraperInput,
    TopicName,
    TopicScore,
)
from pulseiq.pipeline.scraper import (
    ReviewScraper,
    ScraperBlockedError,
    _EXTRACT_REVIEWS_JS,
    _SCROLL_PANEL_JS,
    _make_review_id,
)
from pulseiq.pipeline.topic_extractor import TopicExtractor
from pulseiq.utils.cache import CacheManager
from pulseiq.utils.llm_client import LLMClient
from pulseiq.utils.scraper_utils import (
    get_browser_context,
    normalize_business_key,
    parse_relative_date,
    rate_limit_delay,
)

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())


class CompetitorBenchmarker:
    def __init__(
        self,
        scraper: ReviewScraper,
        extractor: TopicExtractor,
        llm: LLMClient,
    ) -> None:
        self.scraper = scraper
        self.extractor = extractor
        self.llm = llm

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(self, inp: CompetitorInput) -> CompetitorOutput:
        target_inp = inp.target

        # Scrape + annotate the target business
        rprint(f"[bold]Scraping target:[/bold] {target_inp.business_name}")
        target_out = await self.scraper.run(target_inp)
        target_annotated = await self.extractor.run(target_out.reviews)
        target_profile = _build_profile(
            target_out.business_key,
            target_inp.business_name,
            target_inp.location,
            target_annotated,
        )

        # Discover competitors AND scrape them in a single Maps session.
        # Critical: clicking from a search-results feed gives the full 4-tab
        # place layout (with Reviews). Navigating to a place URL directly
        # gives a 2-tab layout that doesn't load review data.
        search_url = (
            "https://www.google.com/maps/search/"
            f"{quote_plus(target_inp.location)}+{quote_plus(target_inp.business_name)}"
        )
        raw_competitor_data = await self._discover_and_scrape(
            search_url=search_url,
            target_name=target_inp.business_name,
            location=target_inp.location,
            count=inp.competitor_count,
            max_reviews_each=50,
        )

        if not raw_competitor_data:
            raise RuntimeError(
                f"No competitors found or scraped for '{target_inp.business_name}' in "
                f"'{target_inp.location}'. Both carousel and search fallback returned no data."
            )

        # Topic-extract sequentially with rate limiting
        semaphore = asyncio.Semaphore(1)
        competitor_profiles: list[BusinessProfile] = []
        for comp_name, raw_reviews in raw_competitor_data:
            async with semaphore:
                annotated = await self.extractor.run(raw_reviews)
                await rate_limit_delay()
            key = normalize_business_key(comp_name, target_inp.location)
            profile = _build_profile(key, comp_name, target_inp.location, annotated)
            competitor_profiles.append(profile)
            rprint(
                f"[green]  {comp_name!r}: {profile.review_count} reviews, "
                f"rating={profile.overall_rating:.1f}[/green]"
            )

        if len(competitor_profiles) < 2:
            rprint(
                f"[yellow]Warning: only {len(competitor_profiles)} competitor(s) "
                f"scraped (need ≥2 for reliable benchmarking)[/yellow]"
            )

        gaps = _compute_gaps(target_profile, competitor_profiles)

        return CompetitorOutput(
            target_profile=target_profile,
            competitor_profiles=competitor_profiles,
            gaps=gaps,
        )

    # ------------------------------------------------------------------
    # Combined competitor discovery + scraping (single browser session)
    #
    # IMPORTANT: Google Maps shows a full 4-tab place layout (Overview,
    # Menu, Reviews, About) only when you arrive via a search results feed
    # → click. Navigating directly to a place URL gives a 2-tab layout
    # (Overview, About only) with NO review data in the DOM.
    #
    # Solution: keep a SINGLE browser session open for the entire
    # competitor workflow. Navigate back to the original search page
    # between competitors so every click originates from the feed.
    # ------------------------------------------------------------------

    async def _discover_and_scrape(
        self,
        search_url: str,
        target_name: str,
        location: str,
        count: int,
        max_reviews_each: int,
    ) -> list[tuple[str, list]]:
        """Return list of (competitor_name, raw_reviews) via single Maps session."""
        from datetime import date as _date
        from pulseiq.models.schemas import Platform, RawReview

        results: list[tuple[str, list]] = []

        async with async_playwright() as pw:
            ctx = await get_browser_context(pw)
            page = await ctx.new_page()
            try:
                await page.goto(search_url, wait_until="domcontentloaded", timeout=30_000)
                await asyncio.sleep(5.0)

                target_key = normalize_business_key(target_name, location)

                # --- Primary: "People also search for" carousel ---
                # Click target listing first to get into the place panel
                if "/maps/place/" not in page.url:
                    first = page.locator('[role="feed"] [role="article"]').first
                    if await first.count() > 0:
                        await first.click()
                        try:
                            await page.wait_for_url(re.compile(r"/maps/place/"), timeout=10_000)
                        except PlaywrightTimeout:
                            pass
                        await asyncio.sleep(3.0)

                # Scroll the place panel to expose the carousel
                for _ in range(5):
                    await page.evaluate(
                        "() => { const m = document.querySelector('[role=\"main\"]');"
                        " if(m) m.scrollTop += 600; }"
                    )
                    await asyncio.sleep(0.8)

                carousel_names = await page.evaluate(r"""() => {
                    const heads = Array.from(document.querySelectorAll(
                        'h2, h3, [role="heading"]'
                    ));
                    const heading = heads.find(h => /also\s+search/i.test(h.textContent));
                    if (!heading) return [];
                    let container = heading.parentElement;
                    for (let i = 0; i < 6; i++) {
                        if (!container) break;
                        const items = Array.from(container.querySelectorAll(
                            'a[href*="/maps/place/"], button[jsaction*="place"]'
                        ));
                        if (items.length > 0) {
                            return items.slice(0, 8).map(el => {
                                const lbl = el.getAttribute('aria-label') || '';
                                const txt = el.textContent.trim();
                                return (lbl || txt)
                                    .replace(/[\d.]+\s+stars?.*/i, '')
                                    .replace(/\([\d,]+\).*/g, '')
                                    .trim();
                            }).filter(n => n.length > 2);
                        }
                        container = container.parentElement;
                    }
                    return [];
                }""")

                # Filter out the target
                competitor_names: list[str] = []
                for n in carousel_names:
                    if normalize_business_key(n, location) != target_key and n not in competitor_names:
                        competitor_names.append(n)
                    if len(competitor_names) >= count:
                        break

                if competitor_names:
                    rprint(f"[green]Competitors (carousel):[/green] {competitor_names}")

                # --- Fallback: collect names from the search results feed ---
                if len(competitor_names) < count:
                    # Navigate back to search results
                    await page.goto(search_url, wait_until="domcontentloaded", timeout=30_000)
                    await asyncio.sleep(5.0)

                    if "/maps/place/" in page.url:
                        # Direct redirect — strip first word for a more generic query
                        generic = " ".join(target_name.split()[1:]) or target_name
                        generic_url = (
                            "https://www.google.com/maps/search/"
                            f"{quote_plus(location)}+{quote_plus(generic)}"
                        )
                        await page.goto(generic_url, wait_until="domcontentloaded", timeout=30_000)
                        await asyncio.sleep(5.0)

                    articles = page.locator('[role="feed"] [role="article"]')
                    feed_count = await articles.count()
                    rprint(f"[dim]  Feed fallback: {feed_count} listings[/dim]")

                    for i in range(min(feed_count, count + 3)):
                        article = articles.nth(i)
                        label = await _article_label(article)
                        if not label or len(label) < 3:
                            continue
                        if normalize_business_key(label, location) == target_key:
                            continue
                        if label not in competitor_names:
                            competitor_names.append(label)
                        if len(competitor_names) >= count:
                            break

                    if competitor_names:
                        rprint(f"[green]Competitors (feed):[/green] {competitor_names[:count]}")

                # --- Scrape each competitor by returning to the feed and clicking ---
                for comp_name in competitor_names[:count]:
                    rprint(f"[dim]  Scraping: {comp_name!r}[/dim]")
                    comp_reviews: list = []
                    try:
                        # Go back to a search that returns a results feed
                        await page.goto(search_url, wait_until="domcontentloaded", timeout=30_000)
                        await asyncio.sleep(5.0)

                        if "/maps/place/" in page.url:
                            # Specific query redirected — use generic
                            generic = " ".join(target_name.split()[1:]) or target_name
                            generic_url = (
                                "https://www.google.com/maps/search/"
                                f"{quote_plus(location)}+{quote_plus(generic)}"
                            )
                            await page.goto(generic_url, wait_until="domcontentloaded", timeout=30_000)
                            await asyncio.sleep(5.0)

                        # Find the competitor's listing in the feed
                        articles = page.locator('[role="feed"] [role="article"]')
                        feed_count = await articles.count()
                        comp_lower = comp_name.lower()
                        clicked = False
                        for i in range(min(feed_count, 8)):
                            article = articles.nth(i)
                            h_text = (await _article_label(article)).lower()
                            if h_text and any(w in h_text for w in comp_lower.split() if len(w) > 3):
                                await article.click()
                                clicked = True
                                break
                        if not clicked:
                            rprint(f"[yellow]    {comp_name!r} not found in feed — skipping[/yellow]")
                            continue

                        try:
                            await page.wait_for_url(re.compile(r"/maps/place/"), timeout=10_000)
                        except PlaywrightTimeout:
                            pass
                        await asyncio.sleep(3.0)

                        # Reviews tab
                        rev_tab = page.get_by_role("tab", name=re.compile(r"review", re.I))
                        if await rev_tab.count() > 0:
                            await rev_tab.first.click()
                            await asyncio.sleep(2.0)

                        # Sort newest
                        try:
                            await page.wait_for_selector(
                                '[aria-label*="Sort"], [aria-label*="sort"]', timeout=8_000
                            )
                        except PlaywrightTimeout:
                            pass
                        sort_btn = page.get_by_role("button", name=re.compile(r"sort", re.I))
                        if await sort_btn.count() > 0:
                            await sort_btn.first.click()
                            await asyncio.sleep(1.0)
                            newest = page.get_by_role(
                                "menuitemradio", name=re.compile(r"newest", re.I)
                            )
                            if await newest.count() > 0:
                                await newest.first.click()
                                await asyncio.sleep(2.5)

                        # Gate: wait for reviewer buttons
                        if await page.locator('button[data-href*="contrib"]').count() == 0:
                            await asyncio.sleep(3.0)
                            try:
                                await page.wait_for_selector(
                                    'button[data-href*="contrib"]', timeout=10_000
                                )
                            except PlaywrightTimeout:
                                pass

                        # Scroll
                        for _ in range(20):
                            await page.evaluate(_SCROLL_PANEL_JS)
                            raw_js = await page.evaluate(_EXTRACT_REVIEWS_JS)
                            if len(raw_js) >= max_reviews_each:
                                break
                            await asyncio.sleep(1.8)

                        # Expand truncated reviews
                        see_more = page.get_by_role(
                            "button", name=re.compile(r"^see\s+more$", re.I)
                        )
                        for btn in await see_more.all():
                            try:
                                await btn.click(timeout=1_500)
                                await asyncio.sleep(0.2)
                            except Exception:
                                pass

                        raw_js = await page.evaluate(_EXTRACT_REVIEWS_JS)
                        rprint(f"[dim]    {len(raw_js)} raw reviews[/dim]")

                        biz_key = normalize_business_key(comp_name, location)
                        for item in raw_js[:max_reviews_each]:
                            try:
                                reviewer = (item.get("reviewerName") or "Anonymous").strip() or "Anonymous"
                                rating = float(item.get("rating") or 0)
                                if not (1.0 <= rating <= 5.0):
                                    continue
                                review_text = (item.get("reviewText") or "").strip()
                                date_raw = item.get("date") or ""
                                review_date = parse_relative_date(date_raw) if date_raw else _date.today()
                                comp_reviews.append(
                                    RawReview(
                                        review_id=_make_review_id(biz_key, reviewer, review_text or reviewer),
                                        business_key=biz_key,
                                        reviewer_name=reviewer,
                                        rating=rating,
                                        review_text=review_text,
                                        date=review_date,
                                        platform=Platform.GOOGLE,
                                    )
                                )
                            except Exception:
                                continue

                    except Exception as e:
                        rprint(f"[yellow]  Error scraping {comp_name!r}: {e}[/yellow]")

                    if comp_reviews:
                        results.append((comp_name, comp_reviews))
                    else:
                        rprint(f"[yellow]  {comp_name!r}: 0 reviews — skipped[/yellow]")

                    await rate_limit_delay()

            except Exception as e:
                rprint(f"[yellow]Discovery/scrape session error: {e}[/yellow]")
            finally:
                browser = ctx.browser
                await ctx.close()
                if browser:
                    await browser.close()

        return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _article_label(article) -> str:
    """Extract the business name from a Maps feed article element.

    Maps articles use [role="heading"] OR a[aria-label] with the name.
    The aria-label often contains "Name, X stars" — strip the rating suffix.
    """
    heading = article.locator('[role="heading"]').first
    if await heading.count() > 0:
        txt = (await heading.text_content() or "").strip()
        if txt:
            return txt

    link = article.locator('a[aria-label]').first
    if await link.count() > 0:
        lbl = (await link.get_attribute("aria-label") or "").strip()
        # strip " 4.5 stars" style suffix
        lbl = re.sub(r",?\s+[\d.]+\s+stars?.*", "", lbl, flags=re.I).strip()
        if lbl:
            return lbl

    return ""


# ---------------------------------------------------------------------------
# Profile construction
# ---------------------------------------------------------------------------

def _build_profile(
    business_key: str,
    business_name: str,
    location: str,
    annotated: list[AnnotatedReview],
) -> BusinessProfile:
    if not annotated:
        return BusinessProfile(
            business_key=business_key,
            business_name=business_name,
            location=location,
            overall_rating=0.0,
            review_count=0,
            topic_scores=[],
        )

    overall_rating = sum(a.raw.rating for a in annotated) / len(annotated)

    # Aggregate sentiment scores per topic (same formula as temporal.py)
    topic_sums: dict[str, list[float]] = {}
    for ar in annotated:
        for tm in ar.topics:
            sign = {"POSITIVE": 1.0, "NEGATIVE": -1.0, "NEUTRAL": 0.0}.get(
                tm.sentiment.value, 0.0
            )
            score = sign * (tm.intensity / 5.0)
            topic_sums.setdefault(tm.topic_name.value, []).append(score)

    topic_scores = [
        TopicScore(
            topic_name=TopicName(t),
            avg_score=round(sum(scores) / len(scores), 3),
            review_count=len(scores),
        )
        for t, scores in topic_sums.items()
    ]

    return BusinessProfile(
        business_key=business_key,
        business_name=business_name,
        location=location,
        overall_rating=round(overall_rating, 2),
        review_count=len(annotated),
        topic_scores=topic_scores,
    )


# ---------------------------------------------------------------------------
# Gap computation
# ---------------------------------------------------------------------------

def _compute_gaps(
    target: BusinessProfile,
    competitors: list[BusinessProfile],
) -> list[CompetitorGap]:
    if not competitors:
        return []

    # Build score lookup {business_key: {topic: avg_score}}
    def _score_map(profile: BusinessProfile) -> dict[str, float]:
        return {ts.topic_name.value: ts.avg_score for ts in profile.topic_scores}

    target_scores = _score_map(target)
    competitor_maps = [_score_map(c) for c in competitors]

    # Union of all topics across all businesses
    all_topics = set(target_scores.keys())
    for cm in competitor_maps:
        all_topics.update(cm.keys())

    gaps: list[CompetitorGap] = []
    for topic in sorted(all_topics):
        t_score = target_scores.get(topic, 0.0)
        # Average across competitors that mention this topic (default 0 if absent)
        comp_scores = [cm.get(topic, 0.0) for cm in competitor_maps]
        comp_avg = sum(comp_scores) / len(comp_scores) if comp_scores else 0.0

        # Rank target among all businesses (1 = best score)
        all_scores = [t_score] + comp_scores
        sorted_scores = sorted(all_scores, reverse=True)
        rank = sorted_scores.index(t_score) + 1

        gaps.append(
            CompetitorGap(
                topic_name=TopicName(topic),
                target_score=round(t_score, 3),
                competitor_avg_score=round(comp_avg, 3),
                gap=round(t_score - comp_avg, 3),
                competitive_rank=rank,
            )
        )

    return gaps


# ---------------------------------------------------------------------------
# __main__ — smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CompetitorBenchmarker smoke test")
    parser.add_argument("business_name")
    parser.add_argument("location")
    parser.add_argument("--competitors", type=int, default=2)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    async def _main() -> None:
        cache = CacheManager()
        llm = LLMClient()
        scraper = ReviewScraper(cache, fresh=args.fresh)
        extractor = TopicExtractor(llm, cache)
        benchmarker = CompetitorBenchmarker(scraper, extractor, llm)

        out = await benchmarker.run(
            CompetitorInput(
                target=ScraperInput(
                    business_name=args.business_name,
                    location=args.location,
                    platforms=[Platform.GOOGLE],
                    max_reviews=50,
                ),
                competitor_count=args.competitors,
            )
        )

        # Target summary
        t = out.target_profile
        rprint(f"\n[bold cyan]Target:[/bold cyan] {t.business_name} — {t.location}")
        rprint(f"  Reviews: {t.review_count} | Rating: {t.overall_rating:.2f}")

        # Competitor summaries
        rprint(f"\n[bold cyan]Competitors ({len(out.competitor_profiles)}):[/bold cyan]")
        for c in out.competitor_profiles:
            rprint(f"  {c.business_name}: {c.review_count} reviews | {c.overall_rating:.2f} ★")

        # Gap table
        rprint("\n[bold]Gap table (target vs competitor avg):[/bold]")
        rprint(
            f"  {'Topic':20s} {'Target':>8s} {'CompAvg':>9s} {'Gap':>7s} {'Rank':>5s}"
        )
        rprint("  " + "-" * 55)
        for g in sorted(out.gaps, key=lambda x: -abs(x.gap)):
            direction = "▲" if g.gap > 0 else "▼" if g.gap < 0 else "="
            rprint(
                f"  {g.topic_name.value:20s} {g.target_score:8.3f} "
                f"{g.competitor_avg_score:9.3f} {g.gap:+7.3f} {direction} "
                f"{'#'+str(g.competitive_rank):>4s}"
            )

        # Assertions
        assert out.target_profile.review_count > 0, "Target has no reviews"
        assert len(out.competitor_profiles) >= 1, "No competitors scraped"
        assert len(out.gaps) > 0, "No gaps computed"
        rprint("\n[green]Smoke test assertions passed.[/green]")

    asyncio.run(_main())
