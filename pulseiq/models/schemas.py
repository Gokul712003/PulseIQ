from __future__ import annotations

from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Platform(str, Enum):
    GOOGLE = "google"
    YELP = "yelp"
    TRIPADVISOR = "tripadvisor"


class TopicName(str, Enum):
    FOOD_QUALITY = "FOOD_QUALITY"
    SERVICE_SPEED = "SERVICE_SPEED"
    STAFF_ATTITUDE = "STAFF_ATTITUDE"
    PRICE_VALUE = "PRICE_VALUE"
    AMBIENCE = "AMBIENCE"
    CLEANLINESS = "CLEANLINESS"
    PORTION_SIZE = "PORTION_SIZE"
    CONSISTENCY = "CONSISTENCY"
    PARKING = "PARKING"
    OTHER = "OTHER"


class Sentiment(str, Enum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    NEUTRAL = "NEUTRAL"


class Confidence(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class DriftSeverity(str, Enum):
    AMBER = "AMBER"
    RED = "RED"


class EffortLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class TimeBucket(str, Enum):
    LAST_30D = "last_30d"
    D31_90 = "31_90d"
    D91_180 = "91_180d"
    OLDER = "180d_plus"


# ---------------------------------------------------------------------------
# Agent 0 — Scraper
# ---------------------------------------------------------------------------

class RawReview(BaseModel):
    review_id: str
    business_key: str
    reviewer_name: str
    rating: float = Field(ge=1.0, le=5.0)
    review_text: str
    date: date
    platform: Platform


class ScraperInput(BaseModel):
    business_name: str
    location: str
    platforms: list[Platform] = Field(default_factory=lambda: [Platform.GOOGLE])
    max_reviews: int = Field(default=150, ge=30, le=300)
    fresh: bool = False


class ScraperOutput(BaseModel):
    business_key: str
    business_name: str
    location: str
    reviews: list[RawReview]
    scraped_at: datetime
    source_platforms: list[Platform]
    from_cache: bool


# ---------------------------------------------------------------------------
# Agent 1 — Topic Extractor
# ---------------------------------------------------------------------------

class TopicMention(BaseModel):
    topic_name: TopicName
    sentiment: Sentiment
    intensity: int = Field(ge=1, le=5)
    specific_quote: str


class TopicExtractionOutput(BaseModel):
    review_id: str
    topics: list[TopicMention] = Field(default_factory=list)


class AnnotatedReview(BaseModel):
    raw: RawReview
    topics: list[TopicMention]

    @classmethod
    def sanitise_quotes(cls, review_text: str, topics: list[TopicMention]) -> list[TopicMention]:
        sanitised = []
        for t in topics:
            if t.specific_quote not in review_text:
                t = t.model_copy(update={"specific_quote": review_text[:80]})
            sanitised.append(t)
        return sanitised


# ---------------------------------------------------------------------------
# Agent 2 — Temporal Drift Analyser
# ---------------------------------------------------------------------------

class TemporalInput(BaseModel):
    annotated_reviews: list[AnnotatedReview]
    analysis_date: date


class BucketTopicScore(BaseModel):
    topic_name: TopicName
    bucket: TimeBucket
    avg_sentiment_score: float
    review_count: int
    positive_pct: float
    negative_pct: float


class DriftEvent(BaseModel):
    topic_name: TopicName
    from_bucket: TimeBucket
    to_bucket: TimeBucket
    change_pct: float
    severity: DriftSeverity
    llm_interpretation: str | None = None


class TemporalOutput(BaseModel):
    bucket_scores: list[BucketTopicScore]
    drift_events: list[DriftEvent]
    interpretation_summary: str | None = None


# ---------------------------------------------------------------------------
# Agent 3 — Competitor Benchmarker
# ---------------------------------------------------------------------------

class CompetitorInput(BaseModel):
    target: ScraperInput
    competitor_count: int = Field(default=3, ge=1, le=5)


class TopicScore(BaseModel):
    topic_name: TopicName
    avg_score: float
    review_count: int


class BusinessProfile(BaseModel):
    business_key: str
    business_name: str
    location: str
    overall_rating: float
    review_count: int
    topic_scores: list[TopicScore]


class CompetitorGap(BaseModel):
    topic_name: TopicName
    target_score: float
    competitor_avg_score: float
    gap: float
    competitive_rank: int = Field(ge=1, le=4)


class CompetitorOutput(BaseModel):
    target_profile: BusinessProfile
    competitor_profiles: list[BusinessProfile]
    gaps: list[CompetitorGap]


# ---------------------------------------------------------------------------
# Agent 4 — Causal Diagnostician
# ---------------------------------------------------------------------------

class DiagnosticInput(BaseModel):
    annotated_reviews: list[AnnotatedReview]
    temporal_output: TemporalOutput
    competitor_output: CompetitorOutput
    business_name: str
    location: str
    party_perspective: str | None = None


class Hypothesis(BaseModel):
    what_changed: str
    when_approx: str
    evidence: str
    confidence: Confidence
    related_topics: list[TopicName]


class ActionItem(BaseModel):
    day: int = Field(ge=1, le=7)
    action: str
    target_topic: TopicName
    expected_impact: str
    effort: EffortLevel


class DiagnosticOutput(BaseModel):
    one_sentence_diagnosis: str
    hypotheses: list[Hypothesis]
    action_plan: list[ActionItem]
    generated_at: datetime


# ---------------------------------------------------------------------------
# Full report (all agents combined)
# ---------------------------------------------------------------------------

class FullReport(BaseModel):
    scraper_output: ScraperOutput
    temporal_output: TemporalOutput
    competitor_output: CompetitorOutput
    diagnostic_output: DiagnosticOutput
    generated_at: datetime


# ---------------------------------------------------------------------------
# Compare command
# ---------------------------------------------------------------------------

class CompareOutput(BaseModel):
    profile_a: BusinessProfile
    profile_b: BusinessProfile
    gaps: list[CompetitorGap]
    winner_by_topic: dict[str, str]
