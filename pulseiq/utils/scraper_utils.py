from __future__ import annotations

import asyncio
import random
import re
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from playwright.async_api import BrowserContext, Page

# ---------------------------------------------------------------------------
# User-agent pool — 8 strings, Chrome 120/121 Win/Mac/Linux + Firefox 121
# ---------------------------------------------------------------------------

_USER_AGENTS: list[str] = [
    # Chrome 120 — Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    # Chrome 121 — Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    # Chrome 120 — macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    # Chrome 121 — macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    # Chrome 120 — Linux
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    # Chrome 121 — Linux
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    # Firefox 121 — Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
    # Firefox 121 — macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:121.0) Gecko/20100101 Firefox/121.0",
]


# ---------------------------------------------------------------------------
# Browser context
# ---------------------------------------------------------------------------

async def get_browser_context(playwright) -> "BrowserContext":
    """Launch headless Chromium with a random UA, 1280×800 viewport, en-US locale."""
    browser = await playwright.chromium.launch(headless=True)
    context = await browser.new_context(
        user_agent=random.choice(_USER_AGENTS),
        viewport={"width": 1280, "height": 800},
        locale="en-US",
    )
    return context


# ---------------------------------------------------------------------------
# Review scroll helper
# ---------------------------------------------------------------------------

_DEFAULT_SCROLL_JS = """
    (function() {
        const candidates = [
            document.querySelector('[role="main"]'),
            document.querySelector('div[tabindex="-1"]'),
            document.querySelector('[data-review-id]')?.closest('[style*="overflow"]'),
            document.body,
        ];
        const panel = candidates.find(Boolean);
        if (panel) panel.scrollTop = panel.scrollHeight;
    })();
"""


async def scroll_to_load_reviews(
    page: "Page",
    max_reviews: int,
    *,
    review_selector: str = "[data-review-id]",
    scroll_js: str | None = None,
) -> None:
    """Scroll until *max_reviews* items appear or 3 consecutive iterations load nothing new."""
    js = scroll_js or _DEFAULT_SCROLL_JS
    no_change = 0
    prev_count = 0

    for _ in range(200):  # hard cap — prevents infinite loops
        current = await page.locator(review_selector).count()

        if current >= max_reviews:
            break

        if current == prev_count:
            no_change += 1
            if no_change >= 3:
                break
        else:
            no_change = 0

        prev_count = current
        await page.evaluate(js)
        await asyncio.sleep(1.5)


# ---------------------------------------------------------------------------
# Relative date parser — pure regex + timedelta, no LLM
# ---------------------------------------------------------------------------

def parse_relative_date(text: str) -> date:
    """Convert a human-readable review date string to a ``datetime.date``.

    Handles relative strings ("2 days ago", "a week ago", "last month", …)
    and absolute strings ("Jan 2024", "January 15, 2024").  Falls back to
    today if the input cannot be parsed.
    """
    text_orig = text.strip()
    t = text_orig.lower()
    today = date.today()

    # ----- instant / keyword matches -----
    if t in ("just now", "today", "an hour ago", "a few seconds ago", "a few hours ago"):
        return today

    if t == "yesterday":
        return today - timedelta(days=1)

    if t in ("last month", "a month ago"):
        return today - timedelta(days=30)

    if t == "last year":
        return _subtract_years(today, 1)

    # ----- "X hours ago" → same calendar day -----
    if re.match(r"^\d+\s+hours?\s+ago$", t):
        return today

    # ----- "X days ago" / "a day ago" -----
    m = re.match(r"^(a|\d+)\s+days?\s+ago$", t)
    if m:
        n = 1 if m.group(1) == "a" else int(m.group(1))
        return today - timedelta(days=n)

    # ----- "X weeks ago" / "a week ago" -----
    m = re.match(r"^(a|\d+)\s+weeks?\s+ago$", t)
    if m:
        n = 1 if m.group(1) == "a" else int(m.group(1))
        return today - timedelta(weeks=n)

    # ----- "X months ago" / "a month ago" -----
    m = re.match(r"^(a|\d+)\s+months?\s+ago$", t)
    if m:
        n = 1 if m.group(1) == "a" else int(m.group(1))
        return today - timedelta(days=n * 30)

    # ----- "X years ago" / "a year ago" -----
    m = re.match(r"^(a|\d+)\s+years?\s+ago$", t)
    if m:
        n = 1 if m.group(1) == "a" else int(m.group(1))
        return _subtract_years(today, n)

    # ----- "Jan 2024" / "January 2024" — no day, use the 1st -----
    m = re.match(r"^([a-z]+)\s+(\d{4})$", t)
    if m:
        month_word = m.group(1).capitalize()
        year = m.group(2)
        for fmt in ("%B %Y", "%b %Y"):
            try:
                return datetime.strptime(f"{month_word} {year}", fmt).date().replace(day=1)
            except ValueError:
                continue

    # ----- absolute dates: "January 15, 2024" / "Jan 15, 2024" / "15 Jan 2024" -----
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(text_orig, fmt).date()
        except ValueError:
            continue

    return today  # fallback — caller receives today rather than a crash


def _subtract_years(d: date, n: int) -> date:
    """Return *d* minus *n* years, clamping Feb-29 to Feb-28 in non-leap years."""
    try:
        return d.replace(year=d.year - n)
    except ValueError:  # Feb 29 on a non-leap year
        return d.replace(year=d.year - n, day=28)


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------

async def rate_limit_delay() -> None:
    """Sleep for a random interval between 1.5 and 3.5 seconds."""
    await asyncio.sleep(random.uniform(1.5, 3.5))


def random_user_agent() -> str:
    """Return a random UA string from the pool."""
    return random.choice(_USER_AGENTS)


# ---------------------------------------------------------------------------
# Business key normalisation
# ---------------------------------------------------------------------------

def normalize_business_key(name: str, location: str) -> str:
    """Return a lowercase slug containing only [a-z0-9_] characters.

    Example: "Sharma's Biryani House", "Chennai" → "sharmas_biryani_house_chennai"
    """
    combined = f"{name}_{location}".lower()
    combined = re.sub(r"[^a-z0-9]+", "_", combined)
    return combined.strip("_")
