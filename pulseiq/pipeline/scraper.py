"""Agent 0 — ReviewScraper.

Build order: Yelp (httpx + BS4 → Playwright fallback) then Google Maps (Playwright).
Fallback chain: Google Maps blocked → Yelp httpx → Yelp Playwright → ScraperBlockedError.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sys
from datetime import date, datetime
from urllib.parse import quote_plus

import httpx
from bs4 import BeautifulSoup
from playwright.async_api import TimeoutError as PlaywrightTimeout
from playwright.async_api import async_playwright
from rich import print as rprint

from pulseiq.models.schemas import Platform, RawReview, ScraperInput, ScraperOutput
from pulseiq.utils.cache import CacheManager
from pulseiq.utils.scraper_utils import (
    get_browser_context,
    normalize_business_key,
    parse_relative_date,
    random_user_agent,
    rate_limit_delay,
)

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

_HTTPX_TIMEOUT = 20  # seconds

# Scroll the place-detail panel (not [role="feed"] which is the search results sidebar)
_SCROLL_PANEL_JS = """() => {
    const panel = Array.from(document.querySelectorAll('div')).find(el => {
        const s = window.getComputedStyle(el);
        return (s.overflowY === 'auto' || s.overflowY === 'scroll')
               && el.scrollHeight > el.clientHeight + 50
               && el.getAttribute('role') !== 'feed';
    });
    if (panel) { panel.scrollTop += 900; return panel.scrollTop; }
    return -1;
}"""

# Extract reviews from Google Maps using button[data-href*="contrib"] as stable anchors.
# [data-review-id] no longer exists on Maps; reviewer profile buttons are the reliable hook.
_EXTRACT_REVIEWS_JS = r"""() => {
    const DATE_RE = /(\d+\s+(second|minute|hour|day|week|month|year)s?\s+ago|yesterday|just\s+now|a\s+(day|week|month|year)\s+ago|last\s+(week|month|year))/i;
    const SKIP_RE = /^(Like|Share|More|New|See more|Dine in|Takeaway|Delivery|Order type)$/i;

    const buttons = Array.from(document.querySelectorAll('button[data-href*="contrib"]'))
        .filter(el => el.textContent.trim().length > 2);

    const seen = new Set();
    const reviews = [];

    for (const btn of buttons) {
        const dh = btn.dataset.href || '';
        const m = dh.match(/contrib\/(\d+)/);
        if (!m) continue;
        const cid = m[1];
        if (seen.has(cid)) continue;
        seen.add(cid);

        // Walk up to the smallest container that owns an exact "N star(s)" label
        let container = btn;
        let starEl = null;
        for (let i = 0; i < 15; i++) {
            container = container.parentElement;
            if (!container) break;
            starEl = Array.from(container.querySelectorAll('[aria-label]'))
                .find(el => /^[1-5]\s+stars?$/i.test(el.getAttribute('aria-label')));
            if (starEl) break;
        }
        if (!container || !starEl) continue;

        // Reviewer name — strip Local Guide badge, counts, middle-dot separators
        const rawName = btn.textContent.trim();
        const reviewerName = rawName
            .replace(/Local\s+Guide.*$/i, '')
            .replace(/\d+\s+reviews?.*/i, '')
            .replace(/[\xb7·•⋅].*$/, '')
            .replace(/\s+/g, ' ')
            .trim() || rawName.substring(0, 40);

        const starMatch = starEl.getAttribute('aria-label').match(/^([1-5])\s+star/i);
        const rating = starMatch ? parseInt(starMatch[1]) : 0;
        if (!rating) continue;

        // Date — extract the date token from element text, not the full string
        let dateTxt = '';
        for (const el of container.querySelectorAll('span, div')) {
            const t = el.textContent.trim();
            if (t.length > 60) continue;
            const dm = t.match(DATE_RE);
            if (dm) { dateTxt = dm[0]; break; }
        }

        // Review text — span[lang] is Google's locale tag; fallback: longest clean span
        const langSpan = container.querySelector('span[lang]');
        let reviewText = langSpan ? langSpan.textContent.trim() : '';
        if (!reviewText || reviewText.length < 10) {
            let best = '';
            for (const el of container.querySelectorAll('span, p')) {
                const t = el.textContent.trim();
                if (t.length < 15 || SKIP_RE.test(t)) continue;
                if (DATE_RE.test(t) && t.length < 50) continue;
                if (t.length > best.length && t.length < 2000) best = t;
            }
            reviewText = best;
        }

        reviews.push({ reviewerName, rating, date: dateTxt, reviewText: reviewText.substring(0, 800) });
    }
    return reviews;
}"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_review_id(business_key: str, reviewer: str, text: str) -> str:
    raw = f"{business_key}:{reviewer}:{text[:50]}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _parse_iso_date(date_str: str) -> date:
    if not date_str:
        return date.today()
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.strptime(date_str[:19], fmt).date()
        except ValueError:
            continue
    return parse_relative_date(date_str)


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------

class ScraperBlockedError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Agent 0
# ---------------------------------------------------------------------------

class ReviewScraper:
    MIN_ACCEPTABLE = 15

    def __init__(self, cache: CacheManager, fresh: bool = False) -> None:
        self.cache = cache
        self.fresh = fresh

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(self, inp: ScraperInput) -> ScraperOutput:
        business_key = normalize_business_key(inp.business_name, inp.location)
        effective_fresh = inp.fresh or self.fresh

        # Cache hit — any platform that has enough reviews
        for platform in inp.platforms:
            cached = self.cache.get_reviews(business_key, platform, fresh=effective_fresh)
            if cached and len(cached) >= self.MIN_ACCEPTABLE:
                rprint(f"[green]Cache hit[/green]: {len(cached)} reviews for {business_key!r}")
                return ScraperOutput(
                    business_key=business_key,
                    business_name=inp.business_name,
                    location=inp.location,
                    reviews=cached,
                    scraped_at=datetime.utcnow(),
                    source_platforms=[platform],
                    from_cache=True,
                )

        reviews, source_platform = await self._scrape_with_fallback(inp, business_key)

        if not reviews:
            raise ScraperBlockedError(
                f"All scrapers failed for '{inp.business_name}' in '{inp.location}'"
            )

        self.cache.set_reviews(business_key, source_platform, reviews)
        return ScraperOutput(
            business_key=business_key,
            business_name=inp.business_name,
            location=inp.location,
            reviews=reviews,
            scraped_at=datetime.utcnow(),
            source_platforms=[source_platform],
            from_cache=False,
        )

    # ------------------------------------------------------------------
    # Fallback chain
    # ------------------------------------------------------------------

    async def _scrape_with_fallback(
        self, inp: ScraperInput, business_key: str
    ) -> tuple[list[RawReview], Platform]:
        platforms = list(inp.platforms)
        # Always append Yelp as final fallback if not already listed
        if Platform.YELP not in platforms:
            platforms.append(Platform.YELP)

        best: list[RawReview] = []
        best_platform: Platform = platforms[0]

        for platform in platforms:
            try:
                if platform == Platform.GOOGLE:
                    reviews = await self._google_playwright(
                        inp.business_name, inp.location, inp.max_reviews, business_key
                    )
                elif platform == Platform.YELP:
                    reviews = await self._yelp(
                        inp.business_name, inp.location, inp.max_reviews, business_key
                    )
                else:
                    continue

                if len(reviews) >= self.MIN_ACCEPTABLE:
                    return reviews, platform

                if len(reviews) > len(best):
                    best, best_platform = reviews, platform

            except ScraperBlockedError as e:
                rprint(f"[yellow]⚠  {platform.value} blocked: {e}[/yellow]")
            except Exception as e:
                rprint(f"[yellow]⚠  {platform.value} error: {e}[/yellow]")

        return best, best_platform

    # ------------------------------------------------------------------
    # Yelp — orchestrates httpx → Playwright fallback
    # ------------------------------------------------------------------

    async def _yelp(
        self, name: str, location: str, max_reviews: int, business_key: str
    ) -> list[RawReview]:
        reviews = await self._yelp_httpx(name, location, max_reviews, business_key)
        if len(reviews) < self.MIN_ACCEPTABLE:
            rprint(
                f"[yellow]Yelp httpx: {len(reviews)} reviews "
                f"(< {self.MIN_ACCEPTABLE}) — retrying with Playwright[/yellow]"
            )
            reviews = await self._yelp_playwright(name, location, max_reviews, business_key)
        else:
            rprint(f"[green]Yelp: static HTML[/green] ({len(reviews)} reviews)")
        return reviews

    # ------------------------------------------------------------------
    # Yelp — Path A: httpx + BeautifulSoup4
    # ------------------------------------------------------------------

    async def _yelp_httpx(
        self, name: str, location: str, max_reviews: int, business_key: str
    ) -> list[RawReview]:
        headers = {
            "User-Agent": random_user_agent(),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        async with httpx.AsyncClient(
            headers=headers, follow_redirects=True, timeout=_HTTPX_TIMEOUT
        ) as client:
            # 1. Find the business page path
            search_url = (
                f"https://www.yelp.com/search"
                f"?find_desc={quote_plus(name)}&find_loc={quote_plus(location)}"
            )
            try:
                resp = await client.get(search_url)
            except httpx.HTTPError as e:
                rprint(f"[yellow]Yelp httpx search failed: {e}[/yellow]")
                return []

            soup = BeautifulSoup(resp.text, "html.parser")
            biz_path = self._yelp_find_biz_path(soup)
            if not biz_path:
                rprint("[yellow]Yelp httpx: no business link found in search results[/yellow]")
                return []

            # 2. Paginate review pages
            reviews: list[RawReview] = []
            start = 0
            while len(reviews) < max_reviews:
                page_url = (
                    f"https://www.yelp.com{biz_path}"
                    f"?sort_by=date_desc&start={start}"
                )
                try:
                    resp = await client.get(page_url)
                except httpx.HTTPError:
                    break
                await asyncio.sleep(2.0)  # 2s minimum between page requests

                soup = BeautifulSoup(resp.text, "html.parser")
                page_reviews = self._yelp_extract_static(soup, business_key)
                if not page_reviews:
                    break  # no more reviews or parsing failed
                reviews.extend(page_reviews)
                start += 20

        return reviews[:max_reviews]

    def _yelp_find_biz_path(self, soup: BeautifulSoup) -> str | None:
        """Return the first clean /biz/slug path from a Yelp search results page."""
        for tag in soup.find_all("a", href=re.compile(r"/biz/")):
            href: str = tag.get("href", "")
            path = href.split("?")[0].split("#")[0]
            if re.match(r"^/biz/[^/]+$", path):
                return path
        return None

    def _yelp_extract_static(
        self, soup: BeautifulSoup, business_key: str
    ) -> list[RawReview]:
        """Try extraction strategies in order: JSON-LD → embedded JSON → itemprop."""
        reviews = self._parse_jsonld_reviews(soup, business_key)
        if reviews:
            return reviews
        reviews = self._parse_embedded_json_reviews(soup, business_key)
        if reviews:
            return reviews
        return self._parse_itemprop_reviews(soup, business_key)

    # --- JSON-LD ---

    def _parse_jsonld_reviews(
        self, soup: BeautifulSoup, business_key: str
    ) -> list[RawReview]:
        reviews: list[RawReview] = []
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string or "")
            except (json.JSONDecodeError, TypeError):
                continue
            items = data if isinstance(data, list) else [data]
            for item in items:
                for raw in item.get("review", []):
                    r = self._review_from_schema_org(raw, business_key)
                    if r:
                        reviews.append(r)
        return reviews

    # --- Embedded JSON (Next.js __NEXT_DATA__ or __REDUX_STATE__) ---

    def _parse_embedded_json_reviews(
        self, soup: BeautifulSoup, business_key: str
    ) -> list[RawReview]:
        # Next.js pages expose server-side data in a script with id="__NEXT_DATA__"
        script = soup.find("script", id="__NEXT_DATA__")
        if not (script and script.string):
            return []
        try:
            data = json.loads(script.string)
        except (json.JSONDecodeError, TypeError):
            return []

        candidates = self._find_review_dicts(data)
        reviews = [r for d in candidates if (r := self._review_from_dict(d, business_key))]
        return reviews

    def _find_review_dicts(self, obj: object, depth: int = 0) -> list[dict]:
        """Recursively walk JSON looking for dicts that look like reviews."""
        if depth > 9:
            return []
        results: list[dict] = []
        if isinstance(obj, dict):
            has_text = any(k in obj for k in ("reviewText", "text", "comment"))
            has_rating = any(k in obj for k in ("rating", "ratingValue", "starRating"))
            if has_text and has_rating:
                results.append(obj)
            else:
                for v in obj.values():
                    results.extend(self._find_review_dicts(v, depth + 1))
        elif isinstance(obj, list):
            for item in obj:
                results.extend(self._find_review_dicts(item, depth + 1))
        return results

    # --- itemprop / schema.org HTML markup ---

    def _parse_itemprop_reviews(
        self, soup: BeautifulSoup, business_key: str
    ) -> list[RawReview]:
        reviews: list[RawReview] = []
        for item in soup.find_all(attrs={"itemtype": re.compile(r"schema\.org/Review")}):
            try:
                name_tag = item.find(attrs={"itemprop": "author"})
                name = name_tag.get_text(strip=True) if name_tag else "Anonymous"

                rating_tag = item.find(attrs={"itemprop": "ratingValue"})
                if not rating_tag:
                    continue
                rating = float(
                    rating_tag.get("content") or rating_tag.get_text(strip=True)
                )

                date_tag = item.find(attrs={"itemprop": "datePublished"})
                review_date = (
                    _parse_iso_date(date_tag.get("content") or date_tag.get_text(strip=True))
                    if date_tag
                    else date.today()
                )

                body_tag = item.find(
                    attrs={"itemprop": re.compile(r"description|reviewBody")}
                )
                text = body_tag.get_text(strip=True) if body_tag else ""
                if not text:
                    continue

                reviews.append(
                    RawReview(
                        review_id=_make_review_id(business_key, name, text),
                        business_key=business_key,
                        reviewer_name=name,
                        rating=max(1.0, min(5.0, rating)),
                        review_text=text,
                        date=review_date,
                        platform=Platform.YELP,
                    )
                )
            except (ValueError, TypeError):
                continue
        return reviews

    # --- Schema.org / JSON-LD review object → RawReview ---

    def _review_from_schema_org(
        self, data: dict, business_key: str
    ) -> RawReview | None:
        try:
            author = data.get("author", {})
            name = (
                author.get("name", "Anonymous")
                if isinstance(author, dict)
                else str(author)
            )
            rating_data = data.get("reviewRating", {})
            rating = float(
                rating_data.get("ratingValue", 0)
                if isinstance(rating_data, dict)
                else rating_data
            )
            if not (1.0 <= rating <= 5.0):
                return None
            text = data.get("reviewBody", data.get("description", "")).strip()
            if not text:
                return None
            date_str = data.get("datePublished", "")
            return RawReview(
                review_id=_make_review_id(business_key, name, text),
                business_key=business_key,
                reviewer_name=name,
                rating=rating,
                review_text=text,
                date=_parse_iso_date(date_str),
                platform=Platform.YELP,
            )
        except (ValueError, TypeError, AttributeError):
            return None

    # --- Arbitrary review dict → RawReview ---

    def _review_from_dict(self, data: dict, business_key: str) -> RawReview | None:
        try:
            name = str(
                (data.get("reviewer") or {}).get("displayName")
                or (data.get("user") or {}).get("displayName")
                or data.get("authorName")
                or "Anonymous"
            )
            rating_raw = (
                data.get("rating")
                or data.get("ratingValue")
                or data.get("starRating")
                or 0
            )
            rating = float(rating_raw)
            if not (1.0 <= rating <= 5.0):
                return None
            text_raw = (
                data.get("reviewText")
                or data.get("text")
                or data.get("comment")
                or ""
            )
            text = (
                text_raw.get("text", "") if isinstance(text_raw, dict) else str(text_raw)
            ).strip()
            if not text:
                return None
            date_raw = (
                data.get("localizedDate")
                or data.get("date")
                or data.get("postedAt")
                or ""
            )
            review_date = parse_relative_date(str(date_raw)) if date_raw else date.today()
            return RawReview(
                review_id=_make_review_id(business_key, name, text),
                business_key=business_key,
                reviewer_name=name,
                rating=rating,
                review_text=text,
                date=review_date,
                platform=Platform.YELP,
            )
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Yelp — Path B: Playwright (automatic fallback if httpx < MIN_ACCEPTABLE)
    # ------------------------------------------------------------------

    async def _yelp_playwright(
        self, name: str, location: str, max_reviews: int, business_key: str
    ) -> list[RawReview]:
        reviews: list[RawReview] = []
        async with async_playwright() as pw:
            ctx = await get_browser_context(pw)
            page = await ctx.new_page()
            try:
                search_url = (
                    f"https://www.yelp.com/search"
                    f"?find_desc={quote_plus(name)}&find_loc={quote_plus(location)}"
                )
                await page.goto(search_url, wait_until="domcontentloaded", timeout=30_000)
                await rate_limit_delay()

                # First business link
                biz_link = page.locator('a[href*="/biz/"]').first
                if not await biz_link.count():
                    return []
                href = await biz_link.get_attribute("href", timeout=3_000) or ""
                biz_path = href.split("?")[0].split("#")[0]
                if not re.match(r"^/biz/", biz_path):
                    return []

                biz_url = f"https://www.yelp.com{biz_path}?sort_by=date_desc"
                await page.goto(biz_url, wait_until="domcontentloaded", timeout=30_000)
                await rate_limit_delay()

                # Scroll to trigger lazy-loaded review content
                scroll_rounds = min(max_reviews // 10 + 2, 8)
                for _ in range(scroll_rounds):
                    await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                    await asyncio.sleep(2.0)

                soup = BeautifulSoup(await page.content(), "html.parser")
                reviews = self._yelp_extract_static(soup, business_key)

            except PlaywrightTimeout:
                rprint("[yellow]Yelp Playwright: timed out[/yellow]")
            except Exception as e:
                rprint(f"[yellow]Yelp Playwright error: {e}[/yellow]")
            finally:
                browser = ctx.browser
                await ctx.close()
                if browser:
                    await browser.close()

        rprint(
            f"[{'green' if reviews else 'yellow'}]"
            f"Yelp Playwright: {len(reviews)} reviews[/]"
        )
        return reviews[:max_reviews]

    # ------------------------------------------------------------------
    # Google Maps — Playwright
    # ------------------------------------------------------------------

    async def _google_playwright(
        self, name: str, location: str, max_reviews: int, business_key: str
    ) -> list[RawReview]:
        reviews: list[RawReview] = []
        async with async_playwright() as pw:
            ctx = await get_browser_context(pw)
            page = await ctx.new_page()
            try:
                # location-first avoids direct-place redirects that skip the feed
                search_url = (
                    "https://www.google.com/maps/search/"
                    f"{quote_plus(location)}+{quote_plus(name)}"
                )
                await page.goto(search_url, wait_until="domcontentloaded", timeout=30_000)
                # 5s allows the Maps SPA to fully resolve: specific queries redirect to
                # /place/ within ~4s; generic /search/ queries render their feed listings.
                await asyncio.sleep(5.0)

                if "sorry" in page.url or "accounts.google.com" in page.url:
                    raise ScraperBlockedError("Google Maps returned CAPTCHA or login wall")

                # If on search results, click the first listing to open the place panel
                if "/maps/place/" not in page.url:
                    first_listing = page.locator('[role="feed"] [role="article"]').first
                    if await first_listing.count() > 0:
                        await first_listing.click()
                        try:
                            await page.wait_for_url(re.compile(r"/maps/place/"), timeout=10_000)
                        except PlaywrightTimeout:
                            pass
                        await asyncio.sleep(3.0)

                # Click Reviews tab if present (some Maps layouts omit it; reviews are inline)
                reviews_tab = page.get_by_role("tab", name=re.compile(r"review", re.I))
                if await reviews_tab.count() > 0:
                    await reviews_tab.first.click()
                    try:
                        await page.wait_for_load_state("networkidle", timeout=5_000)
                    except Exception:
                        pass
                    await asyncio.sleep(2.0)

                # Sort by Newest — must use menuitemradio role; get_by_text times out
                # Wait up to 8s for the sort button to appear (reviews may load lazily)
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
                    newest_opt = page.get_by_role(
                        "menuitemradio", name=re.compile(r"newest", re.I)
                    )
                    if await newest_opt.count() > 0:
                        await newest_opt.first.click()
                        try:
                            await page.wait_for_load_state("networkidle", timeout=5_000)
                        except Exception:
                            pass
                        await asyncio.sleep(2.0)

                # Gate: wait for at least one reviewer button before scrolling
                btn_count = await page.locator('button[data-href*="contrib"]').count()
                if btn_count == 0:
                    await asyncio.sleep(3.0)
                    try:
                        await page.wait_for_selector(
                            'button[data-href*="contrib"]', timeout=10_000
                        )
                    except PlaywrightTimeout:
                        pass

                # Scroll place-detail panel (not [role="feed"]) to load more reviews
                for _ in range(25):
                    await page.evaluate(_SCROLL_PANEL_JS)
                    raw = await page.evaluate(_EXTRACT_REVIEWS_JS)
                    if len(raw) >= max_reviews:
                        break
                    await asyncio.sleep(1.8)

                # Expand truncated review text — "See more" only, not navigation buttons
                see_more = page.get_by_role("button", name=re.compile(r"^see\s+more$", re.I))
                for btn in await see_more.all():
                    try:
                        await btn.click(timeout=1_500)
                        await asyncio.sleep(0.2)
                    except Exception:
                        pass

                raw = await page.evaluate(_EXTRACT_REVIEWS_JS)
                rprint(f"Google Maps: {len(raw)} raw reviews extracted")

                for item in raw[:max_reviews]:
                    try:
                        reviewer = (item.get("reviewerName") or "Anonymous").strip() or "Anonymous"
                        rating = float(item.get("rating") or 0)
                        if not (1.0 <= rating <= 5.0):
                            continue
                        review_text = (item.get("reviewText") or "").strip()
                        date_raw = item.get("date") or ""
                        review_date = parse_relative_date(date_raw) if date_raw else date.today()
                        reviews.append(
                            RawReview(
                                review_id=_make_review_id(business_key, reviewer, review_text or reviewer),
                                business_key=business_key,
                                reviewer_name=reviewer,
                                rating=rating,
                                review_text=review_text,
                                date=review_date,
                                platform=Platform.GOOGLE,
                            )
                        )
                    except Exception:
                        continue

            except ScraperBlockedError:
                raise
            except PlaywrightTimeout:
                rprint(
                    f"[yellow]Google Maps: timed out — {len(reviews)} partial[/yellow]"
                )
            except Exception as e:
                rprint(f"[yellow]Google Maps error: {e}[/yellow]")
            finally:
                browser = ctx.browser
                await ctx.close()
                if browser:
                    await browser.close()

        rprint(
            f"[{'green' if len(reviews) >= self.MIN_ACCEPTABLE else 'yellow'}]"
            f"Google Maps: {len(reviews)} reviews[/]"
        )
        return reviews


# ---------------------------------------------------------------------------
# __main__ — dry-run style test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="PulseIQ scraper dry-run")
    parser.add_argument("business_name")
    parser.add_argument("location")
    parser.add_argument("--max-reviews", type=int, default=50)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument(
        "--platform",
        default="google",
        choices=["google", "yelp"],
    )
    args = parser.parse_args()

    async def _main() -> None:
        cache = CacheManager()
        scraper = ReviewScraper(cache, fresh=args.fresh)
        platform = Platform.GOOGLE if args.platform == "google" else Platform.YELP
        inp = ScraperInput(
            business_name=args.business_name,
            location=args.location,
            platforms=[platform],
            max_reviews=args.max_reviews,
            fresh=args.fresh,
        )
        out = await scraper.run(inp)

        print(f"\n{'='*60}")
        print(f"Business : {out.business_name} — {out.location}")
        print(f"Reviews  : {len(out.reviews)}  (from_cache={out.from_cache})")
        print(f"Platforms: {[p.value for p in out.source_platforms]}")

        if out.reviews:
            dates = [r.date for r in out.reviews]
            ratings = [r.rating for r in out.reviews]
            ids_valid = all(len(r.review_id) == 16 for r in out.reviews)
            print(f"Date range : {min(dates)} → {max(dates)}")
            print(f"Ratings    : {min(ratings):.1f} – {max(ratings):.1f}")
            print(f"review_id  : 16-char hex OK = {ids_valid}")
            print(f"\nFirst 3 reviews:")
            for r in out.reviews[:3]:
                print(json.dumps(r.model_dump(mode="json"), indent=2, ensure_ascii=False))
        print("="*60)

    asyncio.run(_main())
