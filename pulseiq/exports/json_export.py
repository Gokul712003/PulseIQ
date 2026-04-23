"""JSON export for PulseIQ full reports."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from pulseiq.models.schemas import FullReport

_REPORTS_DIR = Path("pulseiq_reports")


def export_json(report: FullReport, business_key: str) -> str:
    """Serialise report to JSON and return the file path."""
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    path = _REPORTS_DIR / f"{business_key}_{today}.json"

    data = report.model_dump(mode="json")
    path.write_text(json.dumps(data, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    return str(path)
