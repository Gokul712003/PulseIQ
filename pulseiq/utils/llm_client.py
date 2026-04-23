"""LLM client — litellm wrapper with structured output, retry, and rate limiting."""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import TYPE_CHECKING

import litellm
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    pass

load_dotenv()

_DEFAULT_MODEL = "gpt-4.1-mini"
_DEFAULT_RPM = 60

_JSON_SYSTEM = (
    "You are a JSON-only response engine. "
    "Respond with ONLY valid JSON matching this schema:\n"
    "{schema}\n"
    "No markdown, no code fences. Pure JSON only."
)


class LLMClient:
    def __init__(self, model: str = _DEFAULT_MODEL) -> None:
        self.model = model
        rpm = int(os.getenv("PULSEIQ_RPM", _DEFAULT_RPM))
        self._bucket = _TokenBucket(rpm)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def complete_structured(
        self,
        prompt: str,
        response_model: type[BaseModel],
        system: str | None = None,
    ) -> BaseModel:
        """Call the LLM and parse the response into response_model.

        Retries up to 3 times (backoff 1s / 2s / 4s).
        On parse failure, re-prompts with the validation error.
        """
        schema_str = json.dumps(response_model.model_json_schema(), indent=2)
        base_system = _JSON_SYSTEM.format(schema=schema_str)
        if system:
            base_system = f"{system}\n\n{base_system}"

        last_error: Exception | None = None
        messages: list[dict] = [{"role": "user", "content": prompt}]

        for attempt in range(3):
            if attempt > 0:
                backoff = 2 ** (attempt - 1)  # 1s, 2s, 4s
                time.sleep(backoff)

            self._bucket.acquire()
            try:
                raw = self._call(messages, base_system, json_mode=True)
            except Exception as e:
                last_error = e
                continue

            try:
                data = json.loads(raw)
                return response_model.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as e:
                last_error = e
                # Re-prompt: append assistant reply + error instruction
                messages = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            f"Your response caused a parse error: {e}\n"
                            "Return ONLY valid JSON matching the schema. No explanation."
                        ),
                    },
                ]

        raise RuntimeError(
            f"LLM structured output failed after 3 attempts: {last_error}"
        ) from last_error

    def complete_text(self, prompt: str, system: str | None = None) -> str:
        """Plain-text completion — no JSON parsing, no retries."""
        self._bucket.acquire()
        messages: list[dict] = [{"role": "user", "content": prompt}]
        return self._call(messages, system)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _call(
        self,
        messages: list[dict],
        system: str | None,
        *,
        json_mode: bool = False,
    ) -> str:
        full_messages = []
        if system:
            full_messages.append({"role": "system", "content": system})
        full_messages.extend(messages)

        kwargs: dict = {"temperature": 0.1}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        resp = litellm.completion(
            model=self.model,
            messages=full_messages,
            **kwargs,
        )
        return resp.choices[0].message.content or ""


class _TokenBucket:
    """Simple token-bucket rate limiter (blocking, thread-safe enough for serial use)."""

    def __init__(self, rpm: int) -> None:
        self._rate = rpm / 60.0  # tokens per second
        self._tokens = float(rpm)
        self._capacity = float(rpm)
        self._last = time.monotonic()

    def acquire(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last = now

        if self._tokens < 1.0:
            wait = (1.0 - self._tokens) / self._rate
            time.sleep(wait)
            self._tokens = 0.0
        else:
            self._tokens -= 1.0
