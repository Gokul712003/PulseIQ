from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Generator

from pulseiq.models.schemas import (
    FullReport,
    Platform,
    RawReview,
    TopicMention,
)

DEFAULT_DB_PATH = Path.home() / ".pulseiq" / "cache.db"

_DDL = """
CREATE TABLE IF NOT EXISTS review_cache (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    business_key TEXT    NOT NULL,
    platform     TEXT    NOT NULL,
    scrape_date  TEXT    NOT NULL,
    scraped_at   TEXT    NOT NULL,
    review_json  TEXT    NOT NULL,
    review_count INTEGER NOT NULL,
    UNIQUE(business_key, platform, scrape_date)
);
CREATE INDEX IF NOT EXISTS idx_rc_key_platform
    ON review_cache(business_key, platform);

CREATE TABLE IF NOT EXISTS topic_cache (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    review_id   TEXT NOT NULL UNIQUE,
    topics_json TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tc_review_id
    ON topic_cache(review_id);

CREATE TABLE IF NOT EXISTS report_cache (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    business_key TEXT NOT NULL,
    report_date  TEXT NOT NULL,
    generated_at TEXT NOT NULL,
    report_json  TEXT NOT NULL,
    UNIQUE(business_key, report_date)
);
"""


class CacheManager:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript(_DDL)

    # ------------------------------------------------------------------
    # Review cache
    # ------------------------------------------------------------------

    def get_reviews(
        self, business_key: str, platform: Platform, *, fresh: bool = False
    ) -> list[RawReview] | None:
        if fresh:
            return None
        today = datetime.utcnow().date().isoformat()
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT review_json FROM review_cache
                WHERE business_key = ?
                  AND platform = ?
                  AND scrape_date = ?
                ORDER BY scraped_at DESC
                LIMIT 1
                """,
                (business_key, platform.value, today),
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row["review_json"])
        return [RawReview.model_validate(r) for r in data]

    def set_reviews(
        self, business_key: str, platform: Platform, reviews: list[RawReview]
    ) -> None:
        now = datetime.utcnow()
        payload = json.dumps([r.model_dump(mode="json") for r in reviews])
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO review_cache
                    (business_key, platform, scrape_date, scraped_at, review_json, review_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    business_key,
                    platform.value,
                    now.date().isoformat(),
                    now.isoformat(),
                    payload,
                    len(reviews),
                ),
            )

    # ------------------------------------------------------------------
    # Topic cache  (permanent — never re-run LLM for same review_id)
    # ------------------------------------------------------------------

    def get_topics(self, review_id: str) -> list[TopicMention] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT topics_json FROM topic_cache WHERE review_id = ?",
                (review_id,),
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row["topics_json"])
        return [TopicMention.model_validate(t) for t in data]

    def set_topics(self, review_id: str, topics: list[TopicMention]) -> None:
        payload = json.dumps([t.model_dump(mode="json") for t in topics])
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO topic_cache (review_id, topics_json, created_at)
                VALUES (?, ?, ?)
                """,
                (review_id, payload, datetime.utcnow().isoformat()),
            )

    # ------------------------------------------------------------------
    # Report cache
    # ------------------------------------------------------------------

    def get_report(self, business_key: str) -> FullReport | None:
        today = datetime.utcnow().date().isoformat()
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT report_json FROM report_cache
                WHERE business_key = ?
                  AND report_date = ?
                ORDER BY generated_at DESC
                LIMIT 1
                """,
                (business_key, today),
            ).fetchone()
        if row is None:
            return None
        return FullReport.model_validate(json.loads(row["report_json"]))

    def set_report(self, business_key: str, report: FullReport) -> None:
        now = datetime.utcnow()
        payload = json.dumps(report.model_dump(mode="json"), default=str)
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO report_cache
                    (business_key, report_date, generated_at, report_json)
                VALUES (?, ?, ?, ?)
                """,
                (business_key, now.date().isoformat(), now.isoformat(), payload),
            )

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def clear_business(self, business_key: str) -> None:
        """Remove all cached data for a business (used by --fresh)."""
        with self._conn() as conn:
            conn.execute(
                "DELETE FROM review_cache WHERE business_key = ?", (business_key,)
            )
            conn.execute(
                "DELETE FROM report_cache WHERE business_key = ?", (business_key,)
            )

    def stats(self) -> dict[str, int]:
        """Return row counts for each table — useful for debugging."""
        with self._conn() as conn:
            return {
                "review_cache": conn.execute(
                    "SELECT COUNT(*) FROM review_cache"
                ).fetchone()[0],
                "topic_cache": conn.execute(
                    "SELECT COUNT(*) FROM topic_cache"
                ).fetchone()[0],
                "report_cache": conn.execute(
                    "SELECT COUNT(*) FROM report_cache"
                ).fetchone()[0],
            }
