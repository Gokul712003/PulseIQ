"""Synthetic data test for TemporalDriftAnalyser.

Generates 80 AnnotatedReview objects with deterministic drift patterns:
  - FOOD_QUALITY: positive → neutral → negative across 12 months  → RED drift expected
  - SERVICE_SPEED: consistently mediocre across all 12 months       → NO drift expected
"""

from __future__ import annotations

import random
import sys
from datetime import date, timedelta

if sys.platform == "win32":
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

from pulseiq.models.schemas import (
    AnnotatedReview,
    Platform,
    RawReview,
    Sentiment,
    TemporalInput,
    TopicMention,
    TopicName,
)
from pulseiq.pipeline.temporal import TemporalDriftAnalyser
from pulseiq.utils.llm_client import LLMClient

random.seed(42)

BASE_DATE = date.today()
BIZ_KEY = "test_business_chennai"

_REVIEW_TEXTS = {
    "POSITIVE": ["Great food!", "Loved it!", "Excellent!", "Amazing biryani!", "Best ever!"],
    "NEUTRAL":  ["Not bad", "Okay I guess", "Average", "Decent enough", "Nothing special"],
    "NEGATIVE": ["Terrible!", "Very bad", "Disgusting", "Never again", "Awful experience"],
}


def _fake_id(n: int) -> str:
    return f"{n:016x}"


def _random_date(days_min: int, days_max: int) -> date:
    offset = random.randint(days_min, days_max)
    return BASE_DATE - timedelta(days=offset)


def _make_review(
    n: int,
    topic: TopicName,
    sentiment: Sentiment,
    intensity: int,
    review_date: date,
) -> AnnotatedReview:
    rating = {Sentiment.POSITIVE: random.choice([4.0, 5.0]),
              Sentiment.NEUTRAL:  3.0,
              Sentiment.NEGATIVE: random.choice([1.0, 2.0])}[sentiment]
    text = random.choice(_REVIEW_TEXTS[sentiment.value])
    raw = RawReview(
        review_id=_fake_id(n),
        business_key=BIZ_KEY,
        reviewer_name=f"Reviewer {n}",
        rating=rating,
        review_text=text,
        date=review_date,
        platform=Platform.GOOGLE,
    )
    mention = TopicMention(
        topic_name=topic,
        sentiment=sentiment,
        intensity=intensity,
        specific_quote=text,
    )
    return AnnotatedReview(raw=raw, topics=[mention])


def build_synthetic_reviews() -> list[AnnotatedReview]:
    reviews: list[AnnotatedReview] = []
    n = 0

    # ----------------------------------------------------------------
    # FOOD_QUALITY — RED drift: positive in past, negative recently
    # ----------------------------------------------------------------

    # 12-8 months ago (240-120 days): 20 reviews — POSITIVE, intensity 4-5
    for _ in range(20):
        reviews.append(_make_review(
            n, TopicName.FOOD_QUALITY, Sentiment.POSITIVE,
            random.choice([4, 5]),
            _random_date(days_min=120, days_max=240),
        ))
        n += 1

    # 8-4 months ago (120-60 days): 20 reviews — mix NEUTRAL/POSITIVE, intensity 3
    for _ in range(20):
        sentiment = random.choice([Sentiment.NEUTRAL, Sentiment.POSITIVE])
        reviews.append(_make_review(
            n, TopicName.FOOD_QUALITY, sentiment, 3,
            _random_date(days_min=60, days_max=120),
        ))
        n += 1

    # Last 2 months (0-60 days): 20 reviews — NEGATIVE, intensity 4-5
    for _ in range(20):
        reviews.append(_make_review(
            n, TopicName.FOOD_QUALITY, Sentiment.NEGATIVE,
            random.choice([4, 5]),
            _random_date(days_min=0, days_max=59),
        ))
        n += 1

    # ----------------------------------------------------------------
    # SERVICE_SPEED — NO drift: consistently mediocre across 12 months
    # ----------------------------------------------------------------
    for _ in range(20):
        reviews.append(_make_review(
            n, TopicName.SERVICE_SPEED, Sentiment.NEUTRAL,
            random.choice([2, 3]),
            _random_date(days_min=0, days_max=365),
        ))
        n += 1

    return reviews


def main() -> None:
    reviews = build_synthetic_reviews()
    print(f"Generated {len(reviews)} synthetic reviews")
    print(f"  FOOD_QUALITY: 60 reviews (20 positive/old, 20 mixed/mid, 20 negative/recent)")
    print(f"  SERVICE_SPEED: 20 reviews (consistently neutral across 12 months)\n")

    llm = LLMClient()
    analyser = TemporalDriftAnalyser(llm=llm)
    output = analyser.run(TemporalInput(
        annotated_reviews=reviews,
        analysis_date=BASE_DATE,
    ))

    # ----------------------------------------------------------------
    # Bucket scores for FOOD_QUALITY
    # ----------------------------------------------------------------
    from pulseiq.models.schemas import TopicName as TN
    fq_scores = sorted(
        [s for s in output.bucket_scores if s.topic_name == TN.FOOD_QUALITY],
        key=lambda s: ["180d_plus", "91_180d", "31_90d", "last_30d"].index(s.bucket.value),
    )
    print("=== FOOD_QUALITY bucket scores ===")
    print(f"{'Bucket':15s} {'Reviews':>7s} {'Pos%':>7s} {'Neg%':>7s} {'AvgScore':>9s}")
    print("-" * 50)
    for s in fq_scores:
        print(f"{s.bucket.value:15s} {s.review_count:7d} {s.positive_pct:7.1f} "
              f"{s.negative_pct:7.1f} {s.avg_sentiment_score:9.3f}")

    # ----------------------------------------------------------------
    # Drift events
    # ----------------------------------------------------------------
    print(f"\n=== Drift events ({len(output.drift_events)} found) ===")
    for ev in output.drift_events:
        marker = "🔴 RED" if ev.severity.value == "RED" else "🟡 AMBER"
        print(f"  {marker}  {ev.topic_name.value}  "
              f"{ev.from_bucket.value} → {ev.to_bucket.value}  "
              f"change={ev.change_pct:+.1f}%")
        if ev.llm_interpretation:
            print(f"         Interpretation: {ev.llm_interpretation}")

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    print(f"\n=== Summary ===\n  {output.interpretation_summary}")

    # ----------------------------------------------------------------
    # Assertions
    # ----------------------------------------------------------------
    print("\n=== Assertions ===")
    fq_drift = [e for e in output.drift_events if e.topic_name == TN.FOOD_QUALITY]
    ss_drift = [e for e in output.drift_events if e.topic_name == TN.SERVICE_SPEED]

    assert len(output.drift_events) >= 1, "Expected at least 1 drift event"
    assert any(e.severity.value == "RED" for e in fq_drift), \
        f"Expected RED drift for FOOD_QUALITY, got: {[e.severity for e in fq_drift]}"
    assert len(ss_drift) == 0, \
        f"Expected no drift for SERVICE_SPEED, got: {ss_drift}"
    assert output.interpretation_summary is not None, "Expected interpretation_summary"
    assert any(e.llm_interpretation for e in output.drift_events), \
        "Expected at least one LLM interpretation"

    print("  FOOD_QUALITY RED drift detected       ✓")
    print("  SERVICE_SPEED no drift                ✓")
    print("  At least 1 drift event                ✓")
    print("  LLM interpretation present            ✓")
    print("  interpretation_summary populated      ✓")
    print("\nAll assertions passed.")


if __name__ == "__main__":
    main()
