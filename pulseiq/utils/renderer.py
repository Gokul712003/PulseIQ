"""Rich terminal renderer for PulseIQ full reports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.bar import Bar
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from pulseiq.models.schemas import (
    BucketTopicScore,
    CompetitorGap,
    DriftSeverity,
    EffortLevel,
    FullReport,
    TimeBucket,
    TopicName,
)

if TYPE_CHECKING:
    pass

_DEFAULT_CONSOLE = Console()


class ReportRenderer:
    def render(self, report: FullReport, console: Console | None = None) -> None:
        con = console or _DEFAULT_CONSOLE

        self._render_header(report, con)
        self._render_scorecard(report, con)
        self._render_drift(report, con)
        self._render_competitors(report, con)
        self._render_hypotheses(report, con)
        self._render_action_plan(report, con)

    # ------------------------------------------------------------------
    # 1. Header
    # ------------------------------------------------------------------

    def _render_header(self, report: FullReport, con: Console) -> None:
        s = report.scraper_output
        d = report.diagnostic_output

        overall = (
            sum(r.rating for r in s.reviews) / len(s.reviews) if s.reviews else 0.0
        )

        title = Text()
        title.append(s.business_name, style="bold cyan")
        title.append(f"  ·  {s.location}  ·  ", style="dim")
        title.append(f"{overall:.1f}★", style="bold")
        title.append(f"  ·  {len(s.reviews)} reviews", style="dim")

        diagnosis = Text(d.one_sentence_diagnosis, style="bold yellow")

        body = Text()
        body.append_text(title)
        body.append("\n")
        body.append_text(diagnosis)

        con.print(Panel(body, title="[bold]PulseIQ Report[/bold]", border_style="cyan"))

    # ------------------------------------------------------------------
    # 2. Topic scorecard
    # ------------------------------------------------------------------

    def _render_scorecard(self, report: FullReport, con: Console) -> None:
        bucket_index: dict[tuple[str, str], BucketTopicScore] = {
            (s.topic_name.value, s.bucket.value): s
            for s in report.temporal_output.bucket_scores
        }
        gap_index: dict[str, CompetitorGap] = {
            g.topic_name.value: g for g in report.competitor_output.gaps
        }

        # Collect topics present in any bucket score or gap
        topics = sorted(
            {s.topic_name.value for s in report.temporal_output.bucket_scores}
            | {g.topic_name.value for g in report.competitor_output.gaps}
        )

        table = Table(title="Topic Scorecard", border_style="dim", show_lines=False)
        table.add_column("Topic", style="bold", min_width=18)
        table.add_column("Score", justify="right", min_width=7)
        table.add_column("Trend", justify="center", min_width=6)
        table.add_column("vs Competitors", justify="right", min_width=14)

        for topic in topics:
            recent = bucket_index.get((topic, TimeBucket.LAST_30D.value))
            prev = bucket_index.get((topic, TimeBucket.D31_90.value))

            # Score: most-recent bucket avg, fallback to any bucket
            score_val = None
            if recent:
                score_val = recent.avg_sentiment_score
            else:
                for b in (TimeBucket.D31_90, TimeBucket.D91_180, TimeBucket.OLDER):
                    bs = bucket_index.get((topic, b.value))
                    if bs:
                        score_val = bs.avg_sentiment_score
                        break

            score_str = f"{score_val:+.2f}" if score_val is not None else "  n/a"
            score_style = (
                "green" if score_val and score_val > 0.1
                else "red" if score_val and score_val < -0.1
                else "yellow"
            )

            # Trend
            if recent and prev:
                denom = max(abs(prev.avg_sentiment_score), 0.01)
                change = (recent.avg_sentiment_score - prev.avg_sentiment_score) / denom * 100
                if change > 10:
                    trend = Text("↑", style="green")
                elif change < -10:
                    trend = Text("↓", style="red")
                else:
                    trend = Text("→", style="yellow")
            else:
                trend = Text("–", style="dim")

            # vs Competitors
            gap = gap_index.get(topic)
            if gap:
                arrow = "▲" if gap.gap > 0 else "▼" if gap.gap < 0 else "="
                g_style = "green" if gap.gap > 0 else "red" if gap.gap < 0 else "yellow"
                vs_str = Text(f"{gap.gap:+.2f} {arrow}", style=g_style)
            else:
                vs_str = Text("  n/a", style="dim")

            table.add_row(
                topic,
                Text(score_str, style=score_style),
                trend,
                vs_str,
            )

        con.print(table)

    # ------------------------------------------------------------------
    # 3. Drift events
    # ------------------------------------------------------------------

    def _render_drift(self, report: FullReport, con: Console) -> None:
        events = report.temporal_output.drift_events
        if not events:
            return

        lines: list[Text] = []
        for ev in events:
            direction = "worsened" if ev.change_pct < 0 else "improved"
            border = "red" if ev.severity == DriftSeverity.RED else "yellow"
            severity_label = Text(f"[{ev.severity.value}]", style=border)

            line = Text()
            line.append_text(severity_label)
            line.append(f" {ev.topic_name.value}", style="bold")
            line.append(
                f"  {ev.from_bucket.value} → {ev.to_bucket.value}"
                f"  ({ev.change_pct:+.1f}%  {direction})",
                style="dim",
            )
            if ev.llm_interpretation:
                line.append(f"\n    {ev.llm_interpretation}", style="italic")
            lines.append(line)

        body = Text("\n").join(lines)

        # Border colour is worst severity present
        has_red = any(e.severity == DriftSeverity.RED for e in events)
        con.print(
            Panel(
                body,
                title="[bold]Drift Events[/bold]",
                border_style="red" if has_red else "yellow",
            )
        )

    # ------------------------------------------------------------------
    # 4. Competitor benchmark
    # ------------------------------------------------------------------

    def _render_competitors(self, report: FullReport, con: Console) -> None:
        comp_out = report.competitor_output
        all_profiles = [comp_out.target_profile] + comp_out.competitor_profiles
        if len(all_profiles) < 2:
            return

        # Topics that appear in at least one profile
        topics = sorted(
            {ts.topic_name.value for p in all_profiles for ts in p.topic_scores}
        )
        if not topics:
            return

        MAX_BAR = 20

        def _score(profile, topic: str) -> float:
            for ts in profile.topic_scores:
                if ts.topic_name.value == topic:
                    return ts.avg_score
            return 0.0

        # Normalise to [0,1] across all businesses and topics for bar scaling
        all_scores = [_score(p, t) for p in all_profiles for t in topics]
        min_s = min(all_scores) if all_scores else 0.0
        min_s = min(min_s, 0.0)  # always include 0 in range

        def _bar(score: float) -> str:
            normalised = max(score - min_s, 0) / max(1.0 - min_s, 0.01)
            width = int(normalised * MAX_BAR)
            return "█" * width or "░"

        table = Table(
            title="Competitor Benchmark",
            border_style="dim",
            show_lines=False,
        )
        table.add_column("Topic", style="bold", min_width=18)
        for p in all_profiles:
            label = (
                f"[cyan]{p.business_name[:18]}[/cyan]"
                if p.business_key == comp_out.target_profile.business_key
                else p.business_name[:18]
            )
            table.add_column(label, justify="left", min_width=22)

        for topic in topics:
            row_cells = [topic]
            for p in all_profiles:
                score = _score(p, topic)
                bar = _bar(score)
                style = "cyan" if p.business_key == comp_out.target_profile.business_key else "dim"
                row_cells.append(Text(f"{bar} {score:+.2f}", style=style))
            table.add_row(*row_cells)

        con.print(table)

    # ------------------------------------------------------------------
    # 5. Hypotheses
    # ------------------------------------------------------------------

    def _render_hypotheses(self, report: FullReport, con: Console) -> None:
        hypotheses = report.diagnostic_output.hypotheses
        if not hypotheses:
            return

        lines: list[Text] = []
        for i, h in enumerate(hypotheses, 1):
            conf_style = {
                "HIGH": "green", "MEDIUM": "yellow", "LOW": "red"
            }.get(h.confidence.value, "white")

            line = Text()
            line.append(f"{i}. ", style="bold")
            line.append(f"[{h.confidence.value}] ", style=conf_style)
            line.append(h.what_changed, style="bold")
            line.append(f" — around {h.when_approx}", style="dim")
            line.append(f"\n   Evidence: {h.evidence}", style="italic")
            if h.related_topics:
                topics_str = ", ".join(t.value for t in h.related_topics)
                line.append(f"\n   Topics: {topics_str}", style="dim")
            lines.append(line)

        body = Text("\n\n").join(lines)
        con.print(Panel(body, title="[bold]Hypotheses[/bold]", border_style="blue"))

    # ------------------------------------------------------------------
    # 6. Action plan
    # ------------------------------------------------------------------

    def _render_action_plan(self, report: FullReport, con: Console) -> None:
        plan = report.diagnostic_output.action_plan
        if not plan:
            return

        table = Table(
            title="7-Day Action Plan",
            border_style="dim",
            show_lines=True,
        )
        table.add_column("Day", justify="center", min_width=4, style="bold")
        table.add_column("Action", min_width=42)
        table.add_column("Topic", min_width=16)
        table.add_column("Expected Impact", min_width=28)
        table.add_column("Effort", justify="center", min_width=7)

        effort_styles = {
            EffortLevel.LOW: "green",
            EffortLevel.MEDIUM: "yellow",
            EffortLevel.HIGH: "red",
        }

        for item in sorted(plan, key=lambda x: x.day):
            style = effort_styles.get(item.effort, "white")
            table.add_row(
                str(item.day),
                item.action,
                item.target_topic.value,
                item.expected_impact,
                Text(item.effort.value, style=style),
            )

        con.print(table)


# ---------------------------------------------------------------------------
# __main__ — smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import asyncio
    import sys
    from datetime import date, datetime

    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

    parser = argparse.ArgumentParser(description="ReportRenderer smoke test")
    parser.add_argument("business_name")
    parser.add_argument("location")
    args = parser.parse_args()

    async def _main() -> None:
        from pulseiq.models.schemas import (
            CompetitorInput,
            DiagnosticInput,
            FullReport,
            Platform,
            ScraperInput,
            TemporalInput,
        )
        from pulseiq.pipeline.competitor import CompetitorBenchmarker, _build_profile
        from pulseiq.pipeline.diagnostician import CausalDiagnostician
        from pulseiq.pipeline.scraper import ReviewScraper
        from pulseiq.pipeline.temporal import TemporalDriftAnalyser
        from pulseiq.pipeline.topic_extractor import TopicExtractor
        from pulseiq.utils.cache import CacheManager

        cache = CacheManager()
        llm = LLMClient()

        scraper = ReviewScraper(cache, fresh=False)
        scraper_out = await scraper.run(ScraperInput(
            business_name=args.business_name,
            location=args.location,
            platforms=[Platform.GOOGLE],
            max_reviews=150,
        ))

        extractor = TopicExtractor(llm, cache)
        annotated = await extractor.run(scraper_out.reviews)

        temporal_out = TemporalDriftAnalyser(llm).run(
            TemporalInput(annotated_reviews=annotated, analysis_date=date.today())
        )

        try:
            benchmarker = CompetitorBenchmarker(scraper, extractor, llm)
            competitor_out = await benchmarker.run(CompetitorInput(
                target=ScraperInput(
                    business_name=args.business_name,
                    location=args.location,
                    platforms=[Platform.GOOGLE],
                    max_reviews=50,
                ),
                competitor_count=2,
            ))
        except Exception as e:
            from pulseiq.models.schemas import CompetitorOutput
            target_profile = _build_profile(
                scraper_out.business_key, args.business_name,
                args.location, annotated,
            )
            competitor_out = CompetitorOutput(
                target_profile=target_profile, competitor_profiles=[], gaps=[]
            )

        diagnostician = CausalDiagnostician(llm)
        diagnostic_out = await diagnostician.run(DiagnosticInput(
            annotated_reviews=annotated,
            temporal_output=temporal_out,
            competitor_output=competitor_out,
            business_name=args.business_name,
            location=args.location,
        ))

        report = FullReport(
            scraper_output=scraper_out,
            temporal_output=temporal_out,
            competitor_output=competitor_out,
            diagnostic_output=diagnostic_out,
            generated_at=datetime.utcnow(),
        )

        ReportRenderer().render(report)

        # Also write exports
        from pulseiq.exports.markdown import export_markdown
        from pulseiq.exports.json_export import export_json
        md_path = export_markdown(report, scraper_out.business_key)
        json_path = export_json(report, scraper_out.business_key)
        con = Console()
        con.print(f"\n[dim]Markdown: {md_path}[/dim]")
        con.print(f"[dim]JSON:     {json_path}[/dim]")

    from pulseiq.utils.llm_client import LLMClient
    asyncio.run(_main())
