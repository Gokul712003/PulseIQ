"""Markdown export for PulseIQ full reports."""

from __future__ import annotations

import textwrap
from datetime import date
from pathlib import Path

from pulseiq.models.schemas import DriftSeverity, EffortLevel, FullReport, TimeBucket

_REPORTS_DIR = Path("pulseiq_reports")


def export_markdown(report: FullReport, business_key: str) -> str:
    """Write report to markdown and return the file path."""
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    path = _REPORTS_DIR / f"{business_key}_{today}.md"

    lines: list[str] = []
    s = report.scraper_output
    d = report.diagnostic_output
    t = report.temporal_output
    c = report.competitor_output

    overall = sum(r.rating for r in s.reviews) / len(s.reviews) if s.reviews else 0.0

    # Header
    lines += [
        f"# PulseIQ Report — {s.business_name}",
        f"**Location:** {s.location}  ",
        f"**Overall rating:** {overall:.1f}★  ",
        f"**Reviews analysed:** {len(s.reviews)}  ",
        f"**Generated:** {today}",
        "",
        f"> **{d.one_sentence_diagnosis}**",
        "",
    ]

    # Topic scorecard
    lines += ["## Topic Scorecard", ""]
    lines += ["| Topic | Score | Trend | vs Competitors |"]
    lines += ["|-------|-------|-------|---------------|"]
    bucket_idx = {
        (bs.topic_name.value, bs.bucket.value): bs for bs in t.bucket_scores
    }
    gap_idx = {g.topic_name.value: g for g in c.gaps}
    topics = sorted(
        {bs.topic_name.value for bs in t.bucket_scores} | {g.topic_name.value for g in c.gaps}
    )
    for topic in topics:
        recent = bucket_idx.get((topic, TimeBucket.LAST_30D.value))
        prev = bucket_idx.get((topic, TimeBucket.D31_90.value))
        score_val = (recent or next(
            (bucket_idx.get((topic, b.value)) for b in (
                TimeBucket.D31_90, TimeBucket.D91_180, TimeBucket.OLDER
            ) if bucket_idx.get((topic, b.value))),
            None,
        ))
        score_str = f"{score_val.avg_sentiment_score:+.2f}" if score_val else "n/a"
        if recent and prev:
            denom = max(abs(prev.avg_sentiment_score), 0.01)
            change = (recent.avg_sentiment_score - prev.avg_sentiment_score) / denom * 100
            trend = "↑" if change > 10 else "↓" if change < -10 else "→"
        else:
            trend = "–"
        gap = gap_idx.get(topic)
        vs = f"{gap.gap:+.2f} {'▲' if gap.gap > 0 else '▼'}" if gap else "n/a"
        lines.append(f"| {topic} | {score_str} | {trend} | {vs} |")
    lines.append("")

    # Drift events
    if t.drift_events:
        lines += ["## Drift Events", ""]
        for ev in t.drift_events:
            sev = "🔴" if ev.severity == DriftSeverity.RED else "🟡"
            lines.append(
                f"- {sev} **{ev.topic_name.value}** — "
                f"{ev.from_bucket.value} → {ev.to_bucket.value} "
                f"({ev.change_pct:+.1f}%)"
            )
            if ev.llm_interpretation:
                lines.append(f"  - {ev.llm_interpretation}")
        lines.append("")

    # Competitor benchmark
    if c.competitor_profiles:
        lines += ["## Competitor Benchmark", ""]
        all_profiles = [c.target_profile] + c.competitor_profiles
        comp_topics = sorted(
            {ts.topic_name.value for p in all_profiles for ts in p.topic_scores}
        )
        headers = ["Topic"] + [p.business_name[:20] for p in all_profiles]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join(["----"] * len(headers)) + "|")

        def _score(profile, topic: str) -> str:
            for ts in profile.topic_scores:
                if ts.topic_name.value == topic:
                    return f"{ts.avg_score:+.2f}"
            return "n/a"

        for topic in comp_topics:
            row = [topic] + [_score(p, topic) for p in all_profiles]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    # Hypotheses
    lines += ["## Hypotheses", ""]
    for i, h in enumerate(d.hypotheses, 1):
        lines.append(f"**{i}. [{h.confidence.value}] {h.what_changed}**  ")
        lines.append(f"*When:* {h.when_approx}  ")
        lines.append(f"*Evidence:* {h.evidence}  ")
        if h.related_topics:
            lines.append(f"*Topics:* {', '.join(t.value for t in h.related_topics)}")
        lines.append("")

    # Action plan
    lines += ["## 7-Day Action Plan", ""]
    lines += ["| Day | Action | Topic | Impact | Effort |"]
    lines += ["|-----|--------|-------|--------|--------|"]
    for item in sorted(d.action_plan, key=lambda x: x.day):
        lines.append(
            f"| {item.day} | {item.action} | {item.target_topic.value} "
            f"| {item.expected_impact} | {item.effort.value} |"
        )
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)
