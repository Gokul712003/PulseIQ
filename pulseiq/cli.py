"""PulseIQ CLI — analyse and compare commands."""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import date, datetime
from typing import Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from pulseiq.models.schemas import (
    CompetitorInput,
    CompetitorOutput,
    DiagnosticInput,
    FullReport,
    Platform,
    ScraperInput,
    TemporalInput,
)

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

app = typer.Typer(
    name="pulseiq",
    help="PulseIQ — AI-powered restaurant review intelligence.",
    add_completion=False,
)
con = Console()


# ---------------------------------------------------------------------------
# analyse
# ---------------------------------------------------------------------------

@app.command()
def analyse(
    business_name: str = typer.Argument(..., help="Business name to analyse"),
    location: str = typer.Option(..., "--location", "-l", help="City / area"),
    platforms: list[str] = typer.Option(["google"], "--platforms", help="google|yelp"),
    competitors: int = typer.Option(3, "--competitors", "-c", help="Number of competitors"),
    export: Optional[str] = typer.Option(None, "--export", help="markdown|json"),
    model: str = typer.Option("gpt-4.1-mini", "--model", help="LLM model string"),
    fresh: bool = typer.Option(False, "--fresh", help="Bypass review cache"),
    use_embeddings: bool = typer.Option(False, "--use-embeddings", help="Cluster before LLM"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Scrape only, no LLM"),
) -> None:
    """Full 5-agent analysis pipeline for a single business."""
    asyncio.run(_analyse_async(
        business_name=business_name,
        location=location,
        platforms=platforms,
        competitors=competitors,
        export=export,
        model=model,
        fresh=fresh,
        use_embeddings=use_embeddings,
        dry_run=dry_run,
    ))


async def _analyse_async(
    business_name: str,
    location: str,
    platforms: list[str],
    competitors: int,
    export: Optional[str],
    model: str,
    fresh: bool,
    use_embeddings: bool,
    dry_run: bool,
) -> None:
    from pulseiq.exports.json_export import export_json
    from pulseiq.exports.markdown import export_markdown
    from pulseiq.pipeline.competitor import CompetitorBenchmarker, _build_profile, _compute_gaps
    from pulseiq.pipeline.diagnostician import CausalDiagnostician
    from pulseiq.pipeline.scraper import ReviewScraper
    from pulseiq.pipeline.temporal import TemporalDriftAnalyser
    from pulseiq.pipeline.topic_extractor import TopicExtractor
    from pulseiq.utils.cache import CacheManager
    from pulseiq.utils.llm_client import LLMClient
    from pulseiq.utils.renderer import ReportRenderer

    t0 = time.monotonic()
    cache = CacheManager()
    llm = LLMClient(model=model)
    scraper = ReviewScraper(cache, fresh=fresh)
    extractor = TopicExtractor(llm, cache, use_embeddings=use_embeddings)

    platform_enums = _parse_platforms(platforms)
    scraper_inp = ScraperInput(
        business_name=business_name,
        location=location,
        platforms=platform_enums,
        max_reviews=150,
        fresh=fresh,
    )

    # ── Agent 0 — scrape ──────────────────────────────────────────────
    with _spinner("Scraping reviews…") as spin:
        scraper_out = await scraper.run(scraper_inp)
        reviews = scraper_out.reviews
        plat_str = ", ".join(p.value for p in scraper_out.source_platforms)
        cache_tag = " (cached)" if scraper_out.from_cache else ""
        spin.update("Scraping reviews…",
                    description=f"✔ Scraping reviews — "
                                f"{len(reviews)} reviews, {plat_str}{cache_tag}")

    if dry_run:
        _print_dry_run(scraper_out)
        return

    # ── Agent 1 — topics ──────────────────────────────────────────────
    with _spinner("Extracting topics (Agent 1)…") as spin:
        annotated = await extractor.run(reviews)
        with_topics = sum(1 for a in annotated if a.topics)
        spin.update("Extracting topics (Agent 1)…",
                    description=f"✔ Topics — {with_topics}/{len(annotated)} reviews had text")

    # ── Agent 2 — temporal ────────────────────────────────────────────
    with _spinner("Temporal drift analysis (Agent 2)…") as spin:
        temporal_out = TemporalDriftAnalyser(llm).run(
            TemporalInput(annotated_reviews=annotated, analysis_date=date.today())
        )
        n_drift = len(temporal_out.drift_events)
        spin.update("Temporal drift analysis (Agent 2)…",
                    description=f"✔ Temporal — {n_drift} drift event(s) detected")

    # ── Agent 3 — competitors ─────────────────────────────────────────
    with _spinner(f"Competitor benchmarking (Agent 3, {competitors} competitors)…") as spin:
        try:
            benchmarker = CompetitorBenchmarker(scraper, extractor, llm)
            competitor_out = await benchmarker.run(CompetitorInput(
                target=ScraperInput(
                    business_name=business_name,
                    location=location,
                    platforms=platform_enums,
                    max_reviews=50,
                ),
                competitor_count=competitors,
            ))
            n_comp = len(competitor_out.competitor_profiles)
            spin.update(f"Competitor benchmarking (Agent 3, {competitors} competitors)…",
                        description=f"✔ Competitors — {n_comp} profiled")
        except Exception as e:
            con.print(f"[yellow]  Competitor scrape failed: {e} — continuing without[/yellow]")
            target_profile = _build_profile(
                scraper_out.business_key, business_name, location, annotated
            )
            competitor_out = CompetitorOutput(
                target_profile=target_profile, competitor_profiles=[], gaps=[]
            )

    # ── Agent 4 — diagnose ────────────────────────────────────────────
    with _spinner("Causal diagnosis (Agent 4)…") as spin:
        diagnostic_out = await CausalDiagnostician(llm).run(DiagnosticInput(
            annotated_reviews=annotated,
            temporal_output=temporal_out,
            competitor_output=competitor_out,
            business_name=business_name,
            location=location,
        ))
        spin.update("Causal diagnosis (Agent 4)…",
                    description="✔ Diagnosis complete")

    # ── Assemble + render ─────────────────────────────────────────────
    report = FullReport(
        scraper_output=scraper_out,
        temporal_output=temporal_out,
        competitor_output=competitor_out,
        diagnostic_output=diagnostic_out,
        generated_at=datetime.utcnow(),
    )

    con.rule()
    ReportRenderer().render(report, con)

    # ── Exports ───────────────────────────────────────────────────────
    if export:
        exp = export.lower().strip()
        if exp in ("markdown", "md"):
            path = export_markdown(report, scraper_out.business_key)
            con.print(f"\n[dim]Markdown saved → {path}[/dim]")
        elif exp == "json":
            path = export_json(report, scraper_out.business_key)
            con.print(f"\n[dim]JSON saved → {path}[/dim]")
        else:
            con.print(f"[yellow]Unknown export format {export!r}. Use 'markdown' or 'json'.[/yellow]")

    elapsed = time.monotonic() - t0
    con.print(f"\n[dim]Total runtime: {elapsed:.1f}s[/dim]")


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

@app.command()
def compare(
    business_a: str = typer.Argument(..., help="First business"),
    business_b: str = typer.Argument(..., help="Second business (competitor)"),
    location: str = typer.Option(..., "--location", "-l", help="Shared city / area"),
    model: str = typer.Option("gpt-4.1-mini", "--model", help="LLM model string"),
    fresh: bool = typer.Option(False, "--fresh", help="Bypass review cache"),
) -> None:
    """Side-by-side topic comparison of two businesses (Agents 0+1+3)."""
    asyncio.run(_compare_async(
        business_a=business_a,
        business_b=business_b,
        location=location,
        model=model,
        fresh=fresh,
    ))


async def _compare_async(
    business_a: str,
    business_b: str,
    location: str,
    model: str,
    fresh: bool,
) -> None:
    from pulseiq.models.schemas import BusinessProfile, TopicScore, TopicName
    from pulseiq.pipeline.competitor import _build_profile, _compute_gaps
    from pulseiq.pipeline.scraper import ReviewScraper
    from pulseiq.pipeline.topic_extractor import TopicExtractor
    from pulseiq.utils.cache import CacheManager
    from pulseiq.utils.llm_client import LLMClient
    from pulseiq.models.schemas import CompareOutput

    cache = CacheManager()
    llm = LLMClient(model=model)
    scraper = ReviewScraper(cache, fresh=fresh)
    extractor = TopicExtractor(llm, cache)

    async def _scrape_and_annotate(name: str):
        out = await scraper.run(ScraperInput(
            business_name=name, location=location,
            platforms=[Platform.GOOGLE], max_reviews=100, fresh=fresh,
        ))
        annotated = await extractor.run(out.reviews)
        profile = _build_profile(out.business_key, name, location, annotated)
        return profile

    with _spinner(f"Scraping & extracting {business_a!r}…"):
        profile_a = await _scrape_and_annotate(business_a)

    with _spinner(f"Scraping & extracting {business_b!r}…"):
        profile_b = await _scrape_and_annotate(business_b)

    gaps = _compute_gaps(profile_a, [profile_b])
    winner: dict[str, str] = {}
    for g in gaps:
        winner[g.topic_name.value] = (
            profile_a.business_name if g.gap > 0
            else profile_b.business_name if g.gap < 0
            else "tie"
        )

    compare_out = CompareOutput(
        profile_a=profile_a,
        profile_b=profile_b,
        gaps=gaps,
        winner_by_topic=winner,
    )

    _print_compare(compare_out)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_platforms(platforms: list[str]) -> list[Platform]:
    mapping = {"google": Platform.GOOGLE, "yelp": Platform.YELP}
    result = []
    for p in platforms:
        if p.lower() in mapping:
            result.append(mapping[p.lower()])
        else:
            con.print(f"[yellow]Unknown platform {p!r} — skipping[/yellow]")
    return result or [Platform.GOOGLE]


class _spinner:
    """Context manager that wraps a step in a Rich spinner line."""

    def __init__(self, description: str) -> None:
        self._description = description
        self._progress: Progress | None = None
        self._task_id = None

    def __enter__(self):
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=con,
            transient=False,
        )
        self._progress.start()
        self._task_id = self._progress.add_task(self._description)
        return self

    def update(self, _: str, description: str = "") -> None:
        if self._progress and self._task_id is not None:
            self._progress.update(self._task_id, description=description, completed=1, total=1)

    def __exit__(self, *_) -> None:
        if self._progress:
            self._progress.stop()


def _print_dry_run(scraper_out) -> None:
    from collections import Counter
    reviews = scraper_out.reviews
    if not reviews:
        con.print("[yellow]No reviews scraped.[/yellow]")
        return

    dates = [r.date for r in reviews]
    plat_counts = Counter(r.platform.value for r in reviews)

    con.rule("[bold]Dry-run summary[/bold]")
    con.print(f"[bold]Business:[/bold] {scraper_out.business_name} — {scraper_out.location}")
    con.print(f"[bold]Reviews:[/bold]  {len(reviews)}")
    con.print(f"[bold]Date range:[/bold] {min(dates)} → {max(dates)}")
    con.print("[bold]Platforms:[/bold]")
    for plat, cnt in plat_counts.items():
        con.print(f"  {plat}: {cnt}")
    con.print("\n[dim]--dry-run: no LLM calls made.[/dim]")


def _print_compare(out) -> None:
    from rich.table import Table
    from rich.text import Text

    a, b = out.profile_a, out.profile_b

    con.rule("[bold]Comparison[/bold]")
    con.print(
        f"[bold cyan]{a.business_name}[/bold cyan] ({a.overall_rating:.1f}★, {a.review_count} reviews)"
        f"  vs  "
        f"[bold cyan]{b.business_name}[/bold cyan] ({b.overall_rating:.1f}★, {b.review_count} reviews)"
    )

    table = Table(border_style="dim", show_lines=False)
    table.add_column("Topic", style="bold", min_width=18)
    table.add_column(a.business_name[:20], justify="right", min_width=12)
    table.add_column(b.business_name[:20], justify="right", min_width=12)
    table.add_column("Winner", justify="center", min_width=18)

    for g in sorted(out.gaps, key=lambda x: -abs(x.gap)):
        a_score = f"{g.target_score:+.3f}"
        b_score = f"{g.competitor_avg_score:+.3f}"
        winner = out.winner_by_topic.get(g.topic_name.value, "–")
        w_style = "green" if winner == a.business_name else "red" if winner == b.business_name else "yellow"
        table.add_row(
            g.topic_name.value,
            a_score,
            b_score,
            Text(winner[:18], style=w_style),
        )

    con.print(table)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app()
