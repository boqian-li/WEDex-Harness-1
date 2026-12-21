"""The Gemini (Vertex AI) adapter's wire format, offline. No credentials: the object is built without
__init__ and only `request` / `tamper_reasoning` are exercised."""

from __future__ import annotations

import json

from we_harness.providers.base import Provider
from we_harness.providers.gemini_vertex import GeminiVertex


def _bare():
    p = GeminiVertex.__new__(GeminiVertex)
    Provider.__init__(p, "gemini-4-carbon", "high")
    assert (p.max_output_tokens, p.timeout_s) == (65536, 540)
    return p


TOOLS = [{"name": "note", "description": "write a note",
          "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
                           "additionalProperties": False}}]


def test_function_responses_go_in_their_own_user_turn_before_the_observation():
    """Send function responses in their own turn before the observation."""
    raw = {"role": "model", "parts": [{"functionCall": {"name": "note", "args": {"text": "a"}, "id": "c1"},
                                       "thoughtSignature": "S" * 40}]}
    msgs = [{"role": "user", "parts": [{"type": "text", "text": "task"}, {"type": "image", "jpeg": b"\xff\xd8x"}]},
            {"role": "assistant", "raw": raw},
            {"role": "user", "parts": [{"type": "tool_result", "call_id": "c1", "name": "note", "text": "ok",
                                        "is_error": False},
                                       {"type": "text", "text": "observation"}, {"type": "image", "jpeg": b"\xff\xd8y"}]}]
    body = _bare().request("system", TOOLS, msgs)
    roles = [c["role"] for c in body["contents"]]
    assert roles == ["user", "model", "user", "user"], roles
    fr_turn, obs_turn = body["contents"][2], body["contents"][3]
    assert all("functionResponse" in p for p in fr_turn["parts"]), fr_turn
    assert fr_turn["parts"][0]["functionResponse"] == {"name": "note", "response": {"output": "ok"}, "id": "c1"}
    assert [list(p)[0] for p in obs_turn["parts"]] == ["text", "inlineData"], obs_turn
    assert body["contents"][1] == raw and body["contents"][1] is not raw     # the model turn replayed verbatim (a copy)
    assert body["toolConfig"]["functionCallingConfig"]["mode"] == "VALIDATED"
    assert body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "HIGH"
    decl = body["tools"][0]["functionDeclarations"][0]
    assert decl["name"] == "note" and "parametersJsonSchema" in decl


def test_a_locally_numbered_call_is_answered_without_an_id():
    msgs = [{"role": "user", "parts": [{"type": "tool_result", "call_id": "gemini-local-3", "name": "note", "text": "ok",
                                        "is_error": False}]}]
    body = _bare().request("s", TOOLS, msgs)
    assert body["contents"] == [{"role": "user", "parts": [{"functionResponse": {"name": "note",
                                                                                   "response": {"output": "ok"}}}]}]


def test_tamper_reasoning_corrupts_every_thought_signature_and_leaves_the_original():
    raw = {"role": "model", "parts": [{"functionCall": {"name": "note", "args": {}}, "thoughtSignature": "Q" * 40},
                                      {"functionCall": {"name": "note", "args": {}}}]}
    out = _bare().tamper_reasoning(raw)
    assert out is not None and out["parts"][0]["thoughtSignature"] != raw["parts"][0]["thoughtSignature"]
    assert raw["parts"][0]["thoughtSignature"] == "Q" * 40
    assert _bare().tamper_reasoning({"role": "model", "parts": [{"text": "hi"}]}) is None


def test_thought_summaries_are_asked_for_and_left_out_of_the_replayed_turn():
    """Record thought summaries locally and replay only the required content and signatures."""
    raw = {"role": "model", "parts": [{"text": "I should look first", "thought": True},
                                      {"text": "signed thought", "thought": True, "thoughtSignature": "T" * 40},
                                      {"functionCall": {"name": "note", "args": {"text": "a"}, "id": "c1"},
                                       "thoughtSignature": "S" * 40}]}
    msgs = [{"role": "user", "parts": [{"type": "text", "text": "task"}]}, {"role": "assistant", "raw": raw}]
    body = _bare().request("system", TOOLS, msgs)
    assert body["generationConfig"]["thinkingConfig"]["includeThoughts"] is True
    replayed = body["contents"][1]["parts"]
    assert replayed == raw["parts"][1:], replayed
    assert len(raw["parts"]) == 3, "the recorded turn is untouched"
    only = {"role": "model", "parts": [{"text": "just thinking", "thought": True}]}
    body2 = _bare().request("system", TOOLS, [msgs[0], {"role": "assistant", "raw": only}])
    assert body2["contents"][1] == only, "a turn of nothing but thoughts is replayed whole (an empty turn is rejected)"


def test_a_gemini_api_key_goes_to_the_gemini_api_in_a_header_and_nowhere_else(monkeypatch):
    """An API key takes priority over service account credentials and stays in the request header."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-123")
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    p = GeminiVertex("gemini-4-neon", "high")
    assert p.url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent"
    assert p._headers()["x-goog-api-key"] == "test-key-123" and "Authorization" not in p._headers()
    assert "test-key-123" not in json.dumps(p.describe()) and p.describe()["platform"] == "gemini_api"


def test_a_response_cut_at_the_per_request_cap_is_followed_through_its_continuation_hops():
    """Follow CONTINUATION tokens until the turn finishes. Combine all parts and usage into one recorded
    request and response."""
    p = _bare()
    p._calls, p.url, p.project = 0, "https://x/models/gemini-4-carbon:generateContent", ""
    sent, recs = [], []
    hop1 = {"candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "CONTINUATION",
                            "continuationToken": "TOK1"}],
            "usageMetadata": {"promptTokenCount": 1000, "cachedContentTokenCount": 800, "thoughtsTokenCount": 32765,
                              "candidatesTokenCount": 3}}
    hop2 = {"candidates": [{"content": {"role": "model", "parts": [
                {"text": "done thinking", "thought": True},
                {"functionCall": {"name": "note", "args": {"text": "hi"}}, "thoughtSignature": "SIG"}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1000, "cachedContentTokenCount": 950, "thoughtsTokenCount": 5000,
                              "candidatesTokenCount": 40}, "modelVersion": "gemini-4-carbon"}
    replies = iter([hop1, hop2])

    def post(body):
        sent.append(json.loads(json.dumps(body)))
        return next(replies), 1.5

    p._post = post
    p.evidence = lambda kind, payload: recs.append((kind, payload))
    turn = p.complete("sys", TOOLS, [{"role": "user", "parts": [{"type": "text", "text": "go"}]}], None)
    assert "continuationToken" not in sent[0] and sent[1]["continuationToken"] == "TOK1"
    assert {k: v for k, v in sent[1].items() if k != "continuationToken"} == sent[0]      # the same request again
    assert [c.name for c in turn.tool_calls] == ["note"] and turn.stop_reason == "STOP"
    assert turn.raw_assistant["parts"][-1]["thoughtSignature"] == "SIG" and {"text": ""} not in turn.raw_assistant["parts"]
    assert turn.usage["reasoning_output_tokens"] == 37765 and turn.usage["input_tokens"] == 2000
    assert [k for k, _ in recs] == ["request", "response"] and recs[1][1]["body"]["continuation_hops"] == 2
    assert len(recs[1][1]["hops"]) == 2 and turn.latency_s == 3.0


def test_effort_maps_to_the_documented_level_and_unknown_is_refused():
    """Map xhigh to XHIGH on Neon and reject unknown effort levels."""
    import pytest
    from we_harness.providers import gemini_vertex as g
    assert g._LEVEL["xhigh"] == "XHIGH"
    p = _bare(); p.effort = "xhigh"
    body = p.request("sys", TOOLS, [{"role": "user", "parts": [{"type": "text", "text": "hi"}]}])
    assert body["generationConfig"]["thinkingConfig"]["thinkingLevel"] == "XHIGH"
    with pytest.raises(ValueError):
        g.GeminiVertex("gemini-4-neon", "max")
