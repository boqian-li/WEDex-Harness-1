"""Google Gemini generateContent adapter.

  * Vertex uses GOOGLE_APPLICATION_CREDENTIALS and GOOGLE_CLOUD_PROJECT.
    GOOGLE_API_KEY selects the Gemini API directly and takes precedence
    over the service account. The request body is the same `generateContent` body on both;
  * system prompt as `systemInstruction`; tools as `functionDeclarations` with the full JSON schema
    (`parametersJsonSchema`, the same `wire_schema` the other providers send); `toolConfig` mode VALIDATED: calls
    are held to their schema, but a call is not forced. Combining every schema in mode ANY can exceed the grammar limit. A reply without a tool call is the
    loop's invalid decision, as for the other providers. Several calls in one answer are allowed (the loop checks at
    most one moves);
  * thinking at the configured level (`thinkingConfig.thinkingLevel`, effort high -> HIGH); thought summaries are
    returned (`includeThoughts` true, kept for review) and recorded, but left out when the model
    turn is replayed (parts that are only thought text, with no signature), so the model's input is what it was with
    `includeThoughts` false; every other part, with the `thoughtSignature`s Gemini needs to continue its reasoning,
    is replayed verbatim, append-only;
  * tool results as `functionResponse` parts (with the call's id when Gemini gave one) in a user turn of their own,
    then the observation text and images (`inlineData`, JPEG) in the next user turn;
  * caching is Gemini's implicit prefix caching (append-only history keeps the prefix); cached tokens are reported in
    `cachedContentTokenCount` and included in `promptTokenCount`.
"""

from __future__ import annotations

import copy
import json
import os
import time
from typing import Any

from we_harness.providers.base import Provider, b64, provider_error, strip_images
from we_harness.tools import wire_schema
from we_harness.types import ContinuationError, FatalProviderError, ModelTurn, RetryableError, ToolCall

# Map effort to the model's supported thinking levels. Reject unsupported settings when constructing the
# adapter. See docs.cloud.google.com/gemini-enterprise-agent-platform/models/thinking.
_LEVEL = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH", "xhigh": "XHIGH", "minimal": "MINIMAL"}


def _without_thought_text(raw: dict[str, Any]) -> dict[str, Any]:
    """A model turn as replayed: parts that are only thought-summary text (no signature, no call) are left out, so the
    replayed history is what it was with includeThoughts false; a part carrying a thoughtSignature is kept whole."""
    turn = copy.deepcopy(raw)
    kept = [p for p in turn.get("parts", [])
            if not (p.get("thought") and not p.get("thoughtSignature") and set(p) <= {"thought", "text"})]
    if kept:            # a turn of nothing but thoughts (an invalid decision) is replayed whole: an empty turn is rejected
        turn["parts"] = kept
    return turn


class GeminiVertex(Provider):
    name = "gemini_vertex"

    def __init__(self, model: str, effort: str | None = "high", *, location: str = "global",
                 project_env: str = "GOOGLE_CLOUD_PROJECT", key_env: str = "GOOGLE_APPLICATION_CREDENTIALS",
                 api_key_env: str = "GOOGLE_API_KEY", **kw):
        super().__init__(model, effort, **kw)
        if effort is not None and str(effort).lower() not in _LEVEL:
            raise ValueError(f"gemini_vertex: effort {effort!r} has no thinkingLevel here (known: {', '.join(_LEVEL)})")
        import requests

        self._requests = requests
        self.location = location
        self._calls = 0
        self._api_key = os.environ.get(api_key_env) or None
        if self._api_key:            # the Gemini API with a key
            self.platform, self.project = "gemini_api", ""
            self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            return
        self.platform = "vertex"
        from google.auth.transport.requests import Request
        from google.oauth2 import service_account

        key_file = os.environ.get(key_env)
        if not key_file or not os.path.exists(os.path.expanduser(key_file)):
            raise FatalProviderError(f"{key_env} is not set or the file is missing")
        self.project = os.environ.get(project_env)
        if not self.project:
            raise FatalProviderError(f"{project_env} is not set")
        try:
            self._creds = service_account.Credentials.from_service_account_file(
                os.path.expanduser(key_file), scopes=["https://www.googleapis.com/auth/cloud-platform"])
        except (ValueError, OSError) as e:
            raise FatalProviderError(f"Cannot load service account ({provider_error(e)})") from None
        self._auth_request = Request()
        host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
        self.url = (f"https://{host}/v1/projects/{self.project}/locations/{location}/publishers/google/models/"
                    f"{model}:generateContent")

    def describe(self) -> dict[str, Any]:
        where = {"platform": "vertex"} if self.platform == "vertex" else {"platform": "gemini_api"}
        return {**super().describe(), **where,
                "thinking": f"thinkingLevel {_LEVEL.get(str(self.effort).lower(), 'HIGH')}, includeThoughts (summaries recorded, not replayed)",
                "tool_choice": "VALIDATED (schema-held calls, not forced: ANY is over the size limit with the full tool set)",
                "tool_schema": "parametersJsonSchema (the full JSON schema, wire_schema)"}

    def _headers(self) -> dict[str, str]:
        if self._api_key:
            return {"x-goog-api-key": self._api_key, "Content-Type": "application/json"}
        return {"Authorization": f"Bearer {self._token()}", "Content-Type": "application/json"}

    def _token(self) -> str:
        if not self._creds.valid:
            self._creds.refresh(self._auth_request)
        return self._creds.token

    def request(self, system, tools, messages) -> dict[str, Any]:
        contents: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "assistant":
                contents.append(_without_thought_text(m["raw"]))
                continue
            # Send function responses in a separate user turn before the next observation.
            frs: list[dict[str, Any]] = []
            for p in m["parts"]:
                if p["type"] == "tool_result":
                    fr: dict[str, Any] = {"name": p["name"], "response": {"output": p["text"]}}
                    if p.get("call_id") and not str(p["call_id"]).startswith("gemini-local-"):
                        fr["id"] = p["call_id"]
                    frs.append({"functionResponse": fr})
            if frs:
                contents.append({"role": "user", "parts": frs})
            parts: list[dict[str, Any]] = []
            for p in m["parts"]:
                if p["type"] == "text":
                    parts.append({"text": p["text"]})
                elif p["type"] == "image":
                    parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64(p["jpeg"])}})
            if parts:
                contents.append({"role": "user", "parts": parts})
        gen: dict[str, Any] = {"maxOutputTokens": self.max_output_tokens}
        if self.effort:
            gen["thinkingConfig"] = {"thinkingLevel": _LEVEL.get(str(self.effort).lower(), "HIGH"),
                                     "includeThoughts": True}
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "tools": [{"functionDeclarations": [{"name": t["name"], "description": t["description"],
                                                 "parametersJsonSchema": wire_schema(t["input_schema"])}
                                                for t in tools]}],
            "toolConfig": {"functionCallingConfig": {"mode": "VALIDATED"}},
            "generationConfig": gen,
        }

    def tamper_reasoning(self, raw_assistant):
        """Preflight only: corrupt every thought signature this model turn would replay."""
        if not isinstance(raw_assistant, dict):
            return None
        out, hit = copy.deepcopy(raw_assistant), False
        for part in out.get("parts", []):
            sig = part.get("thoughtSignature")
            if isinstance(sig, str) and len(sig) > 16:
                mid = len(sig) // 2
                part["thoughtSignature"] = sig[:mid] + ("A" * 8 if sig[mid:mid + 8] != "A" * 8 else "B" * 8) + sig[mid + 8:]
                hit = True
        return out if hit else None

    #: continuation hops per decision at most (a response cut at the per-request output cap comes back with
    #: finishReason CONTINUATION and a continuationToken; the cumulative maxOutputTokens ends the chain well before this)
    MAX_HOPS = 8

    def _post(self, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
        t0 = time.monotonic()
        try:
            r = self._requests.post(self.url, json=body, timeout=self.timeout_s, headers=self._headers())
        except Exception as e:  # Token refresh and transport failures
            raise RetryableError(provider_error(e)) from None
        latency = time.monotonic() - t0
        if r.status_code != 200:
            msg = f"HTTP {r.status_code}"
            if r.status_code in (408, 409, 429, 500, 502, 503, 504):
                raise RetryableError(msg)
            low = r.text.lower()
            if r.status_code == 400 and ("thought" in low or "signature" in low or "token count" in low
                                         or "exceeds the maximum" in low):
                raise ContinuationError(f"{msg}: continuation rejected")
            raise FatalProviderError(msg)
        return r.json(), latency

    def _hops(self, body: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
        """The response, followed through CONTINUATION hops (Gemini API "Long decode"): a hop cut at
        the per-request output cap (32,768 tokens for a non-streaming REST call to gemini-4-carbon, often all of it
        thinking) returns finishReason CONTINUATION and a continuationToken; the SAME request is sent again with the
        token, which carries the model's state including its thinking; partial output is not added to contents. The
        hops' parts together are one model turn. Before this fix such a hop ended the decision as "no tool call"."""
        hops, total = [], 0.0
        req = body
        while True:
            resp, lat = self._post(req)
            hops.append(resp)
            total += lat
            cand = (resp.get("candidates") or [{}])[0]
            token = cand.get("continuationToken") if isinstance(cand, dict) else None
            if cand.get("finishReason") != "CONTINUATION" or not token or len(hops) >= self.MAX_HOPS:
                return hops, total
            req = {**body, "continuationToken": token}

    @staticmethod
    def _merged(hops: list[dict[str, Any]]) -> dict[str, Any]:
        """One response body for the decision: every hop's parts in order (none merged into another: thought
        signatures stay on their own parts), the last hop's finishReason, and usage summed over hops (each hop's input
        is billed again, mostly as cached tokens)."""
        if len(hops) == 1:
            return hops[0]
        parts: list[dict[str, Any]] = []
        for h in hops:
            cand = (h.get("candidates") or [{}])[0]
            # an empty text part (a hop that only thought) carries nothing and is not replayed
            parts.extend(p for p in (((cand.get("content") or {}).get("parts")) or []) if p != {"text": ""})
        last = (hops[-1].get("candidates") or [{}])[0]
        usage: dict[str, int] = {}
        for h in hops:
            for k, v in (h.get("usageMetadata") or {}).items():
                if isinstance(v, int):
                    usage[k] = usage.get(k, 0) + v
        cand = {k: v for k, v in last.items() if k not in ("content", "continuationToken")}
        cand["content"] = {"role": "model", "parts": parts}
        out = {"candidates": [cand], "usageMetadata": usage, "continuation_hops": len(hops)}
        for k in ("modelVersion", "responseId"):
            if hops[-1].get(k) is not None:
                out[k] = hops[-1][k]
        if not hops[0].get("candidates"):
            out["promptFeedback"] = hops[0].get("promptFeedback")
        return out

    def complete(self, system, tools, messages, segment) -> ModelTurn:
        body = self.request(system, tools, messages)
        self._record("request", {"body": strip_images(body)})
        hops, latency = self._hops(body)
        resp = self._merged(hops)
        rec: dict[str, Any] = {"body": resp, "latency_s": latency}
        if len(hops) > 1:      # each hop as it came back (the merged body above is what the turn is built from)
            rec["hops"] = [{k: v for k, v in h.items()} for h in hops]
        self._record("response", rec)
        cands = resp.get("candidates") or []
        if not cands:
            block = (resp.get("promptFeedback") or {}).get("blockReason")
            raise FatalProviderError(f"no candidate (blockReason {block})")
        cand = cands[0]
        content = cand.get("content") or {"role": "model", "parts": []}
        content.setdefault("role", "model")
        calls, texts, thoughts_txt = [], [], []
        for part in content.get("parts", []):
            fc = part.get("functionCall")
            if fc is not None:
                self._calls += 1
                cid = fc.get("id") or f"gemini-local-{self._calls}"
                args = fc.get("args")
                calls.append(ToolCall(cid, fc.get("name", ""), args if isinstance(args, dict) else {}))
            elif "text" in part and not part.get("thought"):
                texts.append(part["text"])
            elif part.get("thought") and part.get("text"):
                thoughts_txt.append(part["text"])
        u = resp.get("usageMetadata") or {}
        prompt = int(u.get("promptTokenCount", 0) or 0)
        cached = int(u.get("cachedContentTokenCount", 0) or 0)
        thoughts = int(u.get("thoughtsTokenCount", 0) or 0)
        cand_t = int(u.get("candidatesTokenCount", 0) or 0)
        usage = {"input_tokens": prompt, "output_tokens": cand_t + thoughts,
                 "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0,
                 "reasoning_output_tokens": thoughts,
                 # one meaning across providers: every input token; Gemini's promptTokenCount includes cached ones
                 "input_tokens_total": prompt}
        return ModelTurn(tool_calls=calls, text="\n".join(texts), thinking="\n\n".join(thoughts_txt).strip(),
                         raw_assistant=content, usage=usage,
                         stop_reason=cand.get("finishReason"), model_version=resp.get("modelVersion"),
                         request_id=resp.get("responseId"), latency_s=latency)
