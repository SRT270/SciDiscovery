"""LLM client interface used by every agent.

Agents depend only on this interface, so the Gemini client can be swapped for
another provider (or a scripted client in tests) without touching agent code.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional


class LLMError(RuntimeError):
    """The model returned an unusable response or the request failed."""


class LLMUnavailable(LLMError):
    """No credentials / provider unreachable. Agents degrade gracefully on this."""


@dataclass
class UsageRecord:
    agent: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    kind: str = "text"  # text | json | vision


UsageCallback = Callable[[UsageRecord], None]


def extract_json(text: str) -> Any:
    """Parse JSON from a model response, tolerating ```json fences and prose."""
    if text is None:
        raise LLMError("Empty response")
    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    # Fall back to the outermost object/array
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = t.find(open_c), t.rfind(close_c)
        if start != -1 and end > start:
            try:
                return json.loads(t[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise LLMError(f"Could not parse JSON from model output: {t[:300]}")


class LLMClient:
    """Abstract LLM client."""

    model: str = "unknown"

    def __init__(self) -> None:
        self._usage_cb: Optional[UsageCallback] = None

    def set_usage_callback(self, cb: Optional[UsageCallback]) -> None:
        self._usage_cb = cb

    def _report(self, rec: UsageRecord) -> None:
        if self._usage_cb:
            try:
                self._usage_cb(rec)
            except Exception:  # never let accounting break a run
                pass

    @property
    def available(self) -> bool:
        return True

    def generate(self, prompt: str, *, system: str = "", agent: str = "", temperature: float = 0.4) -> str:
        raise NotImplementedError

    def generate_json(
        self, prompt: str, *, system: str = "", agent: str = "", temperature: float = 0.2, retries: int = 2
    ) -> Any:
        raise NotImplementedError

    def analyze_image(
        self, image_bytes: bytes, prompt: str, *, mime_type: str = "image/png", agent: str = ""
    ) -> Any:
        raise NotImplementedError
