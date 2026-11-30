from types import SimpleNamespace

import pytest

from scidiscovery.llm import GeminiClient, LLMUnavailable, extract_json
from scidiscovery.llm.base import LLMError


class FakeModels:
    def __init__(self, behaviour):
        self.behaviour = behaviour  # model -> Exception | str
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        b = self.behaviour[model]
        if isinstance(b, Exception):
            raise b
        return SimpleNamespace(text=b, usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5,
                                                                      thoughts_token_count=None))


def _client(behaviour, fallbacks):
    c = GeminiClient(api_key="test-key", model="primary", fallback_models=fallbacks, max_attempts=1)
    c._client = SimpleNamespace(models=FakeModels(behaviour))
    return c


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("scidiscovery.llm.gemini.time.sleep", lambda s: None)


def test_failover_on_overload():
    c = _client({"primary": RuntimeError("503 UNAVAILABLE high demand"), "backup": '{"ok": true}'}, ["backup"])
    usage = []
    c.set_usage_callback(usage.append)
    assert c.generate_json("x", agent="a") == {"ok": True}
    assert c._client.models.calls == ["primary", "primary", "backup"]
    assert usage[0].model == "backup" and usage[0].input_tokens == 10


def test_auth_error_is_not_retried():
    c = _client({"primary": RuntimeError("400 API_KEY_INVALID")}, ["backup"])
    with pytest.raises(LLMUnavailable):
        c.generate("x")
    assert c._client.models.calls == ["primary"]


def test_quota_message_with_403_digits_is_transient_not_auth():
    """Regression: a 429 whose text contains '403' must fail over, not be treated as bad credentials."""
    err = RuntimeError("429 RESOURCE_EXHAUSTED. quota metric generate_requests_per_model id 4031 exceeded")
    c = _client({"primary": err, "backup": "fine"}, ["backup"])
    assert c.generate("x") == "fine"


def test_sdk_status_code_attribute_is_used():
    class APIError(Exception):
        code = 401
    c = _client({"primary": APIError("something went wrong"), "backup": "x"}, ["backup"])
    with pytest.raises(LLMUnavailable, match="credentials"):
        c.generate("x")


def test_missing_model_falls_through_then_unavailable():
    c = _client({"primary": RuntimeError("404 NOT_FOUND"), "backup": "hello"}, ["backup"])
    assert c.generate("x") == "hello"
    c2 = _client({"primary": RuntimeError("404 NOT_FOUND")}, [])
    with pytest.raises(LLMUnavailable):
        c2.generate("x")


def test_all_overloaded_raises():
    c = _client({"primary": RuntimeError("503"), "b": RuntimeError("504 DEADLINE_EXCEEDED")}, ["b"])
    with pytest.raises(LLMError, match="All Gemini models failed"):
        c.generate("x")


def test_no_key_unavailable():
    c = GeminiClient(api_key="")
    assert not c.available
    with pytest.raises(LLMUnavailable):
        c.generate("x")


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": [1, 2]} hope this helps') == {"a": [1, 2]}
    assert extract_json("[1, 2]") == [1, 2]
    with pytest.raises(LLMError):
        extract_json("no json here")
