"""Agent 2 — TemporalDriftAnalyser.

Sync pandas pipeline for bucket scoring and drift detection.
Async LLM calls only for detected drift events.
"""

from __future__ import annotations

import asyncio
from datetime import date

import pandas as pd
from rich import print as rprint

from pulseiq.models.schemas import (
    AnnotatedReview,
    BucketTopicScore,
    DriftEvent,
    DriftSeverity,
    TemporalInput,
    TemporalOutput,
    TimeBucket,
    TopicName,
)
from pulseiq.utils.llm_client import LLMClient

# Minimum reviews per bucket for a bucket to be eligible for drift comparison
MIN_BUCKET_REVIEWS = 3

# Drift thresholds (absolute change in positive_pct percentage points)
_AMBER_THRESHOLD = 30.0
_RED_THRESHOLD = 50.0

# Bucket boundaries in days-since-review (ascending age)
_BUCKET_BINS = [0, 30, 90, 180, float("inf")]
_BUCKET_LABELS: list[TimeBucket] = [
    TimeBucket.LAST_30D,
    TimeBucket.D31_90,
    TimeBucket.D91_180,
    TimeBucket.OLDER,
]

# Consecutive pairs ordered oldest → newest for drift comparison
_BUCKET_PAIRS: list[tuple[TimeBucket, TimeBucket]] = [
    (TimeBucket.OLDER,    TimeBucket.D91_180),
    (TimeBucket.D91_180,  TimeBucket.D31_90),
    (TimeBucket.D31_90,   TimeBucket.LAST_30D),
]


class TemporalDriftAnalyser:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    # ------------------------------------------------------------------
    # Public entry point (sync — pandas only)
    # ------------------------------------------------------------------

    def run(self, inp: TemporalInput) -> TemporalOutput:
        df = self._build_dataframe(inp.annotated_reviews, inp.analysis_date)

        if df.empty:
            return TemporalOutput(bucket_scores=[], drift_events=[])

        bucket_scores = self._compute_bucket_scores(df)
        drift_events = self._detect_drift(bucket_scores)

        if drift_events:
            drift_events = asyncio.run(self._interpret_drift(drift_events, bucket_scores))

        summary = self._build_summary(drift_events) if drift_events else None

        return TemporalOutput(
            bucket_scores=bucket_scores,
            drift_events=drift_events,
            interpretation_summary=summary,
        )

    # ------------------------------------------------------------------
    # DataFrame construction
    # ------------------------------------------------------------------

    def _build_dataframe(
        self, annotated: list[AnnotatedReview], analysis_date: date
    ) -> pd.DataFrame:
        rows = []
        for ar in annotated:
            age_days = (analysis_date - ar.raw.date).days
            for tm in ar.topics:
                sentiment_score = self._sentiment_to_score(tm.sentiment.value, tm.intensity)
                rows.append(
                    {
                        "review_id": ar.raw.review_id,
                        "age_days": age_days,
                        "topic_name": tm.topic_name.value,
                        "sentiment": tm.sentiment.value,
                        "intensity": tm.intensity,
                        "sentiment_score": sentiment_score,
                    }
                )

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df["bucket"] = pd.cut(
            df["age_days"],
            bins=_BUCKET_BINS,
            labels=[b.value for b in _BUCKET_LABELS],
            right=False,
        )
        return df

    @staticmethod
    def _sentiment_to_score(sentiment: str, intensity: int) -> float:
        sign = {"POSITIVE": 1.0, "NEGATIVE": -1.0, "NEUTRAL": 0.0}.get(sentiment, 0.0)
        return sign * (intensity / 5.0)

    # ------------------------------------------------------------------
    # Bucket scoring
    # ------------------------------------------------------------------

    def _compute_bucket_scores(self, df: pd.DataFrame) -> list[BucketTopicScore]:
        scores: list[BucketTopicScore] = []
        for (topic, bucket), grp in df.groupby(["topic_name", "bucket"], observed=True):
            if grp.empty:
                continue
            pos_pct = (grp["sentiment"] == "POSITIVE").mean() * 100.0
            neg_pct = (grp["sentiment"] == "NEGATIVE").mean() * 100.0
            scores.append(
                BucketTopicScore(
                    topic_name=TopicName(topic),
                    bucket=TimeBucket(bucket),
                    avg_sentiment_score=float(grp["sentiment_score"].mean()),
                    review_count=len(grp),
                    positive_pct=float(pos_pct),
                    negative_pct=float(neg_pct),
                )
            )
        return scores

    # ------------------------------------------------------------------
    # Drift detection
    # ------------------------------------------------------------------

    def _detect_drift(self, bucket_scores: list[BucketTopicScore]) -> list[DriftEvent]:
        # Index by (topic, bucket) for fast lookup
        index: dict[tuple[str, str], BucketTopicScore] = {
            (s.topic_name.value, s.bucket.value): s for s in bucket_scores
        }

        events: list[DriftEvent] = []
        for from_b, to_b in _BUCKET_PAIRS:
            topics = {s.topic_name.value for s in bucket_scores}
            for topic in topics:
                older = index.get((topic, from_b.value))
                newer = index.get((topic, to_b.value))
                if older is None or newer is None:
                    continue
                if older.review_count < MIN_BUCKET_REVIEWS or newer.review_count < MIN_BUCKET_REVIEWS:
                    continue

                # change_pct: signed, negative = worsening
                denom = max(older.positive_pct, 0.01)
                change_pct = (newer.positive_pct - older.positive_pct) / denom * 100.0
                abs_change = abs(change_pct)

                if abs_change >= _RED_THRESHOLD:
                    severity = DriftSeverity.RED
                elif abs_change >= _AMBER_THRESHOLD:
                    severity = DriftSeverity.AMBER
                else:
                    continue

                events.append(
                    DriftEvent(
                        topic_name=TopicName(topic),
                        from_bucket=from_b,
                        to_bucket=to_b,
                        change_pct=round(change_pct, 1),
                        severity=severity,
                    )
                )

        return events

    # ------------------------------------------------------------------
    # LLM interpretation (async, only called for detected drift events)
    # ------------------------------------------------------------------

    async def _interpret_drift(
        self,
        events: list[DriftEvent],
        bucket_scores: list[BucketTopicScore],
    ) -> list[DriftEvent]:
        index: dict[tuple[str, str], BucketTopicScore] = {
            (s.topic_name.value, s.bucket.value): s for s in bucket_scores
        }
        tasks = [self._interpret_one(ev, index) for ev in events]
        return list(await asyncio.gather(*tasks))

    async def _interpret_one(
        self,
        event: DriftEvent,
        index: dict[tuple[str, str], BucketTopicScore],
    ) -> DriftEvent:
        older = index.get((event.topic_name.value, event.from_bucket.value))
        newer = index.get((event.topic_name.value, event.to_bucket.value))
        direction = "improved" if event.change_pct > 0 else "worsened"
        prompt = (
            f"Topic: {event.topic_name.value}\n"
            f"Trend: {direction} by {abs(event.change_pct):.0f}% "
            f"(from {event.from_bucket.value} to {event.to_bucket.value})\n"
            f"Older bucket — positive: {older.positive_pct:.0f}%, "
            f"negative: {older.negative_pct:.0f}%, n={older.review_count}\n"
            f"Newer bucket — positive: {newer.positive_pct:.0f}%, "
            f"negative: {newer.negative_pct:.0f}%, n={newer.review_count}\n"
            "In one sentence, explain what likely caused this trend for a restaurant."
        )
        try:
            interp = await asyncio.to_thread(self.llm.complete_text, prompt)
            return event.model_copy(update={"llm_interpretation": interp.strip()})
        except Exception as e:
            rprint(f"[yellow]  Drift interpretation failed for {event.topic_name}: {e}[/yellow]")
            return event

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    @staticmethod
    def _build_summary(events: list[DriftEvent]) -> str:
        red_topics = sorted({e.topic_name.value for e in events if e.severity == DriftSeverity.RED})
        amber_topics = sorted({e.topic_name.value for e in events if e.severity == DriftSeverity.AMBER})
        parts = []
        if red_topics:
            parts.append(f"RED drift in {', '.join(red_topics)}")
        if amber_topics:
            parts.append(f"AMBER drift in {', '.join(amber_topics)}")
        return "; ".join(parts) + "." if parts else "No significant drift detected."
