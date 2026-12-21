"""Offline checks for custom transports and list prices."""
import json
from types import SimpleNamespace

import pytest

from we_harness import metrics, providers
from we_harness.evidence import _scrub
from we_harness.providers.anthropic_messages import AnthropicMessages
from we_harness.providers.gemini import Gemini
from we_harness.types import FatalProviderError


def test_custom_messages_client_uses_wire_id_and_keeps_preset_limits():
    sent, events = [], []

    def create(**body):
        sent.append(body)
        return SimpleNamespace(content=[], usage=SimpleNamespace(input_tokens=5, output_tokens=2),
                               model="claude-fable-5-2", stop_reason="end_turn",
                               model_dump=lambda **kw: {"content": []})

    sdk = SimpleNamespace(messages=SimpleNamespace(create=create))
    client = AnthropicMessages("claude-fable-5-2", "xhigh", client=sdk, model_id="local-alias")
    client.evidence = lambda kind, data: events.append((kind, data))
    client.complete("instructions", [], [], 1)
    assert sent[0]["model"] == "local-alias"
    assert sent[0]["max_tokens"] == 64000 and client.timeout_s == 1500
    assert client.describe()["model"] == "claude-fable-5-2"
    assert client.describe()["path"] == "custom_endpoint"
    assert "local-alias" not in json.dumps(events)
    with pytest.raises(ValueError):
        AnthropicMessages("claude-fable-5-2", model_id="local-alias")


def test_custom_gemini_refreshes_auth_each_request(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "unused")
    tokens = iter(["first", "second"])
    endpoint = "https://service.example/generate"
    client = Gemini("gemini-4-neon", endpoint=endpoint, bearer_token=lambda: next(tokens))
    sent = []

    def post(url, **kwargs):
        assert url == endpoint and kwargs["timeout"] == 540
        assert not kwargs["allow_redirects"]
        sent.append(kwargs["headers"])
        return SimpleNamespace(status_code=200, json=lambda: {})

    client._requests = SimpleNamespace(post=post)
    for _ in range(2):
        client._post({})
    assert [h["Authorization"] for h in sent] == ["Bearer first", "Bearer second"]
    assert all("x-goog-api-key" not in h for h in sent)
    assert client.describe()["path"] == "custom_endpoint"
    assert endpoint not in json.dumps(client.describe())
    with pytest.raises(ValueError):
        Gemini("gemini-4-neon", endpoint=endpoint)
    with pytest.raises(ValueError):
        Gemini("gemini-4-neon", endpoint="http://service.example", bearer_token=lambda: "test")
    monkeypatch.delenv("GOOGLE_API_KEY")
    with pytest.raises(FatalProviderError):
        Gemini("gemini-4-neon")


@pytest.mark.parametrize("family,model,price", [
    ("anthropic_messages", "example.claude-opus-5-5", 4.0),
    ("gemini_example", "gemini-4-neon", 3.0),
])
def test_list_prices_and_platform_prices_remain_distinct(family, model, price):
    source = {"provider": family, "platform": "example", "model": model}
    calls = [{"answered": True, "tokens": {"input_uncached": 1000000, "cache_read": 0, "output": 0}}]
    prices = metrics.load_prices()
    assert metrics.cost_of(calls, prices, source)["usd"] == price
    assert metrics.cost_of(calls, {**prices, "default_basis": "platform"}, source)["usd"] is None
    assert metrics.cost_of(calls, prices, {**source, "model": "unknown"})["usd"] is None


def test_credentials_are_scrubbed_without_changing_usage():
    row = _scrub({"auth": {"SERVICE_BEARER_TOKEN_EXAMPLE": "test", "client-secret-access-key": "test",
                           "SAMPLE_API_KEY": "test"}, "input_tokens": 10})
    assert set(row["auth"].values()) == {"<redacted>"}
    assert row["input_tokens"] == 10


def test_openai_endpoint_cannot_override_limits(monkeypatch):
    from we_harness.providers import openai_responses
    monkeypatch.setattr(openai_responses, "OpenAIResponses", lambda *args, **kw: kw)
    cfg = {"provider": "openai_responses", "model": "gpt-6.3-astra", "timeout_s": 300}
    url = "https://service.example/v1"
    assert providers.make(cfg, deployment={"base_url": url}) == {"base_url": url, "timeout_s": 300}
    with pytest.raises(ValueError):
        providers.make(cfg, deployment={"timeout_s": 1})
