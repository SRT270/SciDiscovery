"""Google Gemini client (google-genai SDK) with JSON mode, vision and usage tracking."""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from .base import LLMClient, LLMError, LLMUnavailable, UsageRecord, extract_json

log = logging.getLogger(__name__)


class _Overloaded(LLMError):
    """Transient capacity / timeout error: try the next fallback model."""


def _status_code(e: Exception) -> int | None:
    """HTTP status of an API error: the SDK's ``code`` attribute, else a leading 'NNN ' in the message."""
    code = getattr(e, "code", None)
    if isinstance(code, int):
        return code
    m = re.match(r"\s*(\d{3})\b", str(e))
    return int(m.group(1)) if m else None


class GeminiClient(LLMClient):
    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.6-flash",
        vision_model: str | None = None,
        price_in_per_m: float = 0.30,
        price_out_per_m: float = 2.50,
        max_attempts: int = 4,
        fallback_models: list[str] | None = None,
        timeout_s: int = 120,
    ) -> None:
        super().__init__()
        self.api_key = api_key or ""
        self.model = model
        self.vision_model = vision_model or model
        self.price_in = price_in_per_m
        self.price_out = price_out_per_m
        self.max_attempts = max_attempts
        self.fallback_models = [m for m in (fallback_models or []) if m]
        self._client = None
        self._types = None
        if self.api_key:
            try:
                from google import genai
                from google.genai import types

                self._client = genai.Client(api_key=self.api_key,
                                            http_options=types.HttpOptions(timeout=timeout_s * 1000))
                self._types = types
            except Exception as e:  # SDK missing or invalid config
                log.error("Gemini client init failed: %s", e)
                self._client = None

    @classmethod
    def from_settings(cls, settings) -> "GeminiClient":
        return cls(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            vision_model=settings.gemini_vision_model,
            price_in_per_m=settings.gemini_price_input_per_m,
            price_out_per_m=settings.gemini_price_output_per_m,
            fallback_models=[m.strip() for m in settings.gemini_fallback_models.split(",")],
            timeout_s=settings.gemini_timeout_s,
        )

    @property
    def available(self) -> bool:
        return self._client is not None

    # ------------------------------------------------------------------ core
    def _call(self, model: str, contents: Any, config: Any, agent: str, kind: str) -> str:
        """Call the preferred model; on overload/timeouts fail over to the fallback models."""
        if not self.available:
            raise LLMUnavailable("GEMINI_API_KEY is not configured or the google-genai SDK failed to load")
        chain = [model] + [m for m in self.fallback_models if m != model]
        errors: list[str] = []
        for i, m in enumerate(chain):
            try:
                return self._call_model(m, contents, config, agent, kind,
                                        attempts=self.max_attempts if i == len(chain) - 1 else 2)
            except _Overloaded as e:
                errors.append(f"{m}: {e}")
                log.warning("Gemini model %s overloaded; failing over (%s)", m, str(e)[:120])
            except LLMUnavailable as e:
                if "not available to this key" in str(e) and i < len(chain) - 1:
                    errors.append(f"{m}: not available")
                    continue
                raise
        raise LLMError("All Gemini models failed: " + " | ".join(errors)[:800])

    def _call_model(self, model: str, contents: Any, config: Any, agent: str, kind: str, attempts: int) -> str:
        last_err: Exception | None = None
        transient = False
        for attempt in range(1, attempts + 1):
            t0 = time.time()
            try:
                resp = self._client.models.generate_content(model=model, contents=contents, config=config)
                latency = time.time() - t0
                um = getattr(resp, "usage_metadata", None)
                tin = int(getattr(um, "prompt_token_count", 0) or 0)
                tout = int(getattr(um, "candidates_token_count", 0) or 0) + int(
                    getattr(um, "thoughts_token_count", 0) or 0
                )
                cost = tin / 1e6 * self.price_in + tout / 1e6 * self.price_out
                self._report(UsageRecord(agent, model, tin, tout, cost, latency, kind))
                text = resp.text
                if not text:
                    raise LLMError("Gemini returned an empty response (possibly blocked by safety filters)")
                return text
            except LLMError as e:
                last_err = e
            except Exception as e:
                msg = str(e)
                status = _status_code(e)
                transient = status in (408, 429, 500, 502, 503, 504) or (status is None and any(
                    s in msg for s in ("UNAVAILABLE", "DEADLINE", "RESOURCE_EXHAUSTED", "timed out", "Timeout", "timeout")))
                # Auth / permission errors are not retryable
                if not transient and (status in (401, 403) or any(
                        s in msg for s in ("API_KEY_INVALID", "PERMISSION_DENIED", "UNAUTHENTICATED", "API key not valid"))):
                    raise LLMUnavailable(f"Gemini rejected the credentials: {msg[:300]}") from e
                if not transient and (status == 404 or "NOT_FOUND" in msg):
                    raise LLMUnavailable(
                        f"Gemini model '{model}' is not available to this key; set GEMINI_MODEL / "
                        f"GEMINI_VISION_MODEL in .env: {msg[:300]}") from e
                last_err = e
            if attempt < attempts:
                wait = min(2**attempt, 30)
                log.warning("Gemini %s failed (attempt %d/%d): %s; retrying in %ss", model, attempt, attempts,
                            str(last_err)[:200], wait)
                time.sleep(wait)
        if transient:
            raise _Overloaded(str(last_err)[:300])
        raise LLMError(f"Gemini call failed after {attempts} attempts: {last_err}")

    def _config(self, system: str, temperature: float, json_mode: bool):
        t = self._types
        kwargs: dict[str, Any] = {"temperature": temperature}
        if system:
            kwargs["system_instruction"] = system
        if json_mode:
            kwargs["response_mime_type"] = "application/json"
        return t.GenerateContentConfig(**kwargs)

    # ------------------------------------------------------------------ API
    def generate(self, prompt: str, *, system: str = "", agent: str = "", temperature: float = 0.4) -> str:
        if not self.available:
            raise LLMUnavailable("GEMINI_API_KEY is not configured")
        return self._call(self.model, prompt, self._config(system, temperature, False), agent, "text")

    def generate_json(
        self, prompt: str, *, system: str = "", agent: str = "", temperature: float = 0.2, retries: int = 2
    ) -> Any:
        if not self.available:
            raise LLMUnavailable("GEMINI_API_KEY is not configured")
        cfg = self._config(system, temperature, True)
        last: Exception | None = None
        for _ in range(retries + 1):
            text = self._call(self.model, prompt, cfg, agent, "json")
            try:
                return extract_json(text)
            except LLMError as e:
                last = e
                prompt = prompt + "\n\nIMPORTANT: Your previous answer was not valid JSON. Reply with valid JSON only."
        raise LLMError(str(last))

    def analyze_image(
        self, image_bytes: bytes, prompt: str, *, mime_type: str = "image/png", agent: str = ""
    ) -> Any:
        if not self.available:
            raise LLMUnavailable("GEMINI_API_KEY is not configured")
        t = self._types
        contents = [t.Part.from_bytes(data=image_bytes, mime_type=mime_type), prompt]
        text = self._call(self.vision_model, contents, self._config("", 0.2, True), agent, "vision")
        return extract_json(text)
