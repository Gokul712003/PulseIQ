"""Agent 4 — CausalDiagnostician.

Two sequential LLM calls:
  Call 1 → one_sentence_diagnosis + hypotheses (structured)
  Call 2 → action_plan of exactly 7 items (structured)

Action-plan validation is done in Python, NOT Pydantic. Invalid plan
triggers one re-prompt; if still invalid, accepted with a warning log.
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime

from rich import print as rprint

from pulseiq.models.schemas import (
    ActionItem,
    Confidence,
    DiagnosticInput,
    DiagnosticOutput,
    EffortLevel,
    Hypothesis,
    Sentiment,
    TopicName,
)
from pulseiq.utils.llm_client import LLMClient

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())


# ---------------------------------------------------------------------------
# Intermediate response models (internal only — not exported in schemas)
# ---------------------------------------------------------------------------

from pydantic import BaseModel


class _HypothesesResponse(BaseModel):
    one_sentence_diagnosis: str
    hypotheses: list[Hypothesis]


class _ActionPlanResponse(BaseModel):
    action_plan: list[ActionItem]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class CausalDiagnostician:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def run(self, inp: DiagnosticInput) -> DiagnosticOutput:
        context = _build_context(inp)

        # --- Call 1: hypotheses ---
        hyp_prompt = _hypotheses_prompt(context)
        rprint("[dim]  Diagnostician: calling LLM for hypotheses…[/dim]")
        hyp_result: _HypothesesResponse = await asyncio.to_thread(
            self.llm.complete_structured, hyp_prompt, _HypothesesResponse
        )

        # --- Call 2: action plan ---
        plan_prompt = _action_plan_prompt(hyp_result, inp.business_name)
        rprint("[dim]  Diagnostician: calling LLM for action plan…[/dim]")
        plan_result: _ActionPlanResponse = await asyncio.to_thread(
            self.llm.complete_structured, plan_prompt, _ActionPlanResponse
        )

        # --- Validate action plan (not Pydantic — done here) ---
        plan = plan_result.action_plan
        if not _valid_plan(plan):
            error_msg = (
                f"Invalid plan: got {len(plan)} items with days "
                f"{sorted(i.day for i in plan)}. "
                "Return EXACTLY 7 ActionItem objects, one for each day 1 through 7."
            )
            rprint(f"[yellow]  Action plan invalid — re-prompting: {error_msg}[/yellow]")
            retry_prompt = plan_prompt + f"\n\nPrevious response was rejected: {error_msg}"
            retry_result: _ActionPlanResponse = await asyncio.to_thread(
                self.llm.complete_structured, retry_prompt, _ActionPlanResponse
            )
            plan = retry_result.action_plan
            if not _valid_plan(plan):
                rprint(
                    f"[yellow]  Warning: action plan still invalid after retry "
                    f"({len(plan)} items). Accepting as-is.[/yellow]"
                )

        return DiagnosticOutput(
            one_sentence_diagnosis=hyp_result.one_sentence_diagnosis,
            hypotheses=hyp_result.hypotheses,
            action_plan=plan,
            generated_at=datetime.utcnow(),
        )


def _valid_plan(plan: list[ActionItem]) -> bool:
    return len(plan) == 7 and {item.day for item in plan} == {1, 2, 3, 4, 5, 6, 7}


# ---------------------------------------------------------------------------
# Context extraction
# ---------------------------------------------------------------------------


def _build_context(inp: DiagnosticInput) -> dict:
    # Bottom 3 topics by avg_score across all bucket_scores
    topic_scores: dict[str, list[float]] = {}
    for bs in inp.temporal_output.bucket_scores:
        topic_scores.setdefault(bs.topic_name.value, []).append(bs.avg_sentiment_score)
    topic_avgs = {
        t: sum(scores) / len(scores) for t, scores in topic_scores.items()
    }
    bottom3 = sorted(topic_avgs.items(), key=lambda x: x[1])[:3]

    # Drift events with interpretations
    drift_lines = []
    for ev in inp.temporal_output.drift_events:
        interp = ev.llm_interpretation or "(no interpretation)"
        drift_lines.append(
            f"  [{ev.severity.value}] {ev.topic_name.value}: "
            f"{ev.from_bucket.value} → {ev.to_bucket.value}, "
            f"change={ev.change_pct:+.1f}%\n    → {interp}"
        )

    # Competitive gaps where target lags
    lag_gaps = [g for g in inp.competitor_output.gaps if g.gap < 0]
    gap_lines = [
        f"  {g.topic_name.value}: target={g.target_score:.3f}, "
        f"comp_avg={g.competitor_avg_score:.3f}, gap={g.gap:+.3f} (rank #{g.competitive_rank})"
        for g in sorted(lag_gaps, key=lambda x: x.gap)
    ]

    # Last 5 negative reviews
    negative_reviews = [
        ar for ar in inp.annotated_reviews
        if ar.raw.review_text
        and any(t.sentiment == Sentiment.NEGATIVE for t in ar.topics)
    ]
    negative_reviews.sort(key=lambda ar: ar.raw.date, reverse=True)
    neg_lines = [
        f'  ({ar.raw.date}, {ar.raw.rating}★) "{ar.raw.review_text[:200]}"'
        for ar in negative_reviews[:5]
    ]
    if not neg_lines:
        # Fallback: lowest-rated reviews with any text
        by_rating = sorted(
            [ar for ar in inp.annotated_reviews if ar.raw.review_text],
            key=lambda ar: ar.raw.rating,
        )
        neg_lines = [
            f'  ({ar.raw.date}, {ar.raw.rating}★) "{ar.raw.review_text[:200]}"'
            for ar in by_rating[:5]
        ]

    return {
        "business_name": inp.business_name,
        "location": inp.location,
        "bottom3": bottom3,
        "drift_lines": drift_lines,
        "gap_lines": gap_lines,
        "neg_lines": neg_lines,
    }


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def _hypotheses_prompt(ctx: dict) -> str:
    bottom3_str = "\n".join(
        f"  {t}: avg_score={s:.3f}" for t, s in ctx["bottom3"]
    ) or "  (none)"
    drift_str = "\n".join(ctx["drift_lines"]) or "  (no drift events)"
    gap_str = "\n".join(ctx["gap_lines"]) or "  (no competitive gaps)"
    neg_str = "\n".join(ctx["neg_lines"]) or "  (no negative reviews)"

    return f"""\
You are a restaurant business analyst diagnosing performance issues for a client.

Business: {ctx["business_name"]} — {ctx["location"]}

WORST-PERFORMING TOPICS (bottom 3 by sentiment score):
{bottom3_str}

DRIFT EVENTS (significant changes over time):
{drift_str}

COMPETITIVE GAPS (topics where this business lags competitors):
{gap_str}

RECENT NEGATIVE REVIEWS:
{neg_str}

Based on this data, provide:
1. A single plain-English sentence diagnosing the root cause of the business's issues.
2. Between 3 and 5 hypotheses explaining what changed, when, why, and the evidence.
   Order them HIGH → MEDIUM → LOW confidence.

Confidence levels: HIGH (strong evidence), MEDIUM (partial evidence), LOW (speculative).
Topic names must be one of: {", ".join(t.value for t in TopicName)}.
"""


def _action_plan_prompt(hyp: _HypothesesResponse, business_name: str) -> str:
    hyp_str = "\n".join(
        f"  [{h.confidence.value}] {h.what_changed} (around {h.when_approx}): {h.evidence}"
        for h in hyp.hypotheses
    )

    return f"""\
You are a restaurant operations consultant. Based on the diagnosis below, create a \
concrete 7-day action plan for {business_name}.

DIAGNOSIS: {hyp.one_sentence_diagnosis}

HYPOTHESES:
{hyp_str}

Create EXACTLY 7 ActionItem objects, one for each day (day 1 through day 7).
Each action must be specific, concrete, and implementable by restaurant staff.

Rules:
- Every day 1–7 must appear exactly once.
- Each action must target one topic from: {", ".join(t.value for t in TopicName)}.
- effort must be one of: LOW, MEDIUM, HIGH.
- expected_impact: a short sentence on what improvement to expect.
- action: a concrete instruction (e.g. "Retrain kitchen staff on biryani recipe consistency").
"""


# ---------------------------------------------------------------------------
# __main__ — smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from datetime import date

    parser = argparse.ArgumentParser(description="CausalDiagnostician smoke test")
    parser.add_argument("business_name")
    parser.add_argument("location")
    args = parser.parse_args()

    async def _main() -> None:
        from pulseiq.models.schemas import Platform, ScraperInput
        from pulseiq.pipeline.competitor import CompetitorBenchmarker, _build_profile
        from pulseiq.pipeline.scraper import ReviewScraper
        from pulseiq.pipeline.temporal import TemporalDriftAnalyser
        from pulseiq.pipeline.topic_extractor import TopicExtractor
        from pulseiq.utils.cache import CacheManager

        cache = CacheManager()
        llm = LLMClient()

        # Agent 0 — reviews (from cache)
        rprint("[bold]Loading reviews (Agent 0)…[/bold]")
        scraper = ReviewScraper(cache, fresh=False)
        scraper_out = await scraper.run(ScraperInput(
            business_name=args.business_name,
            location=args.location,
            platforms=[Platform.GOOGLE],
            max_reviews=150,
        ))
        rprint(f"  {len(scraper_out.reviews)} reviews (from_cache={scraper_out.from_cache})")

        # Agent 1 — topics
        rprint("[bold]Extracting topics (Agent 1)…[/bold]")
        extractor = TopicExtractor(llm, cache)
        annotated = await extractor.run(scraper_out.reviews)

        # Agent 2 — temporal
        rprint("[bold]Running temporal analysis (Agent 2)…[/bold]")
        from pulseiq.models.schemas import TemporalInput
        temporal_out = TemporalDriftAnalyser(llm).run(
            TemporalInput(annotated_reviews=annotated, analysis_date=date.today())
        )
        rprint(f"  {len(temporal_out.drift_events)} drift events, "
               f"{len(temporal_out.bucket_scores)} bucket scores")

        # Agent 3 — competitors (use cached if available, else skip)
        rprint("[bold]Loading competitor data (Agent 3)…[/bold]")
        from pulseiq.models.schemas import CompetitorOutput, BusinessProfile, TopicScore, CompetitorGap
        try:
            from pulseiq.pipeline.competitor import CompetitorBenchmarker, _compute_gaps
            benchmarker = CompetitorBenchmarker(scraper, extractor, llm)
            from pulseiq.models.schemas import CompetitorInput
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
            rprint(f"[yellow]  Competitor scrape failed ({e}); using empty competitor data[/yellow]")
            target_profile = _build_profile(
                scraper_out.business_key, args.business_name,
                args.location, annotated
            )
            competitor_out = CompetitorOutput(
                target_profile=target_profile,
                competitor_profiles=[],
                gaps=[],
            )
        rprint(f"  {len(competitor_out.competitor_profiles)} competitors")

        # Agent 4 — diagnose
        rprint("\n[bold]Running diagnostician (Agent 4)…[/bold]")
        from pulseiq.models.schemas import DiagnosticInput
        diagnostician = CausalDiagnostician(llm)
        output = await diagnostician.run(DiagnosticInput(
            annotated_reviews=annotated,
            temporal_output=temporal_out,
            competitor_output=competitor_out,
            business_name=args.business_name,
            location=args.location,
        ))

        # --- Print results ---
        rprint(f"\n[bold yellow]Diagnosis:[/bold yellow] {output.one_sentence_diagnosis}")

        rprint("\n[bold]Hypotheses:[/bold]")
        rprint(f"  {'Conf':8s} {'What changed':35s} {'When':15s}")
        rprint("  " + "-" * 62)
        for h in output.hypotheses:
            conf_color = {"HIGH": "green", "MEDIUM": "yellow", "LOW": "red"}.get(
                h.confidence.value, "white"
            )
            rprint(
                f"  [{conf_color}]{h.confidence.value:8s}[/{conf_color}] "
                f"{h.what_changed[:35]:35s} {h.when_approx[:15]}"
            )

        rprint("\n[bold]7-Day Action Plan:[/bold]")
        rprint(f"  {'Day':>3s}  {'Action':45s}  {'Topic':18s}  {'Effort':6s}")
        rprint("  " + "-" * 80)
        for item in sorted(output.action_plan, key=lambda x: x.day):
            effort_color = {"LOW": "green", "MEDIUM": "yellow", "HIGH": "red"}.get(
                item.effort.value, "white"
            )
            rprint(
                f"  {item.day:>3d}  {item.action[:45]:45s}  "
                f"{item.target_topic.value[:18]:18s}  "
                f"[{effort_color}]{item.effort.value}[/{effort_color}]"
            )

        # --- Assertions ---
        rprint("\n[bold]Validation:[/bold]")
        days_present = {item.day for item in output.action_plan}
        assert len(output.action_plan) == 7, f"Expected 7 items, got {len(output.action_plan)}"
        assert days_present == {1, 2, 3, 4, 5, 6, 7}, f"Missing days: {set(range(1,8)) - days_present}"
        rprint(f"  len(action_plan)==7              ✓")
        rprint(f"  days 1-7 all present             ✓")
        rprint(f"  hypotheses: {len(output.hypotheses)} (expected 3-5)  "
               f"{'✓' if 3 <= len(output.hypotheses) <= 5 else '⚠'}")

    asyncio.run(_main())
