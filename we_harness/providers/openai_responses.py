"""OpenAI Responses API adapter.

Wire choices:
  * store=false + include=["reasoning.encrypted_content"]; every earlier
    output item (reasoning items included) is replayed verbatim, append-only;
  * tools as function tools (strict), tool_choice="required", parallel_tool_calls=true
    (the loop enforces at most one motion per decision).
  * reasoning={"effort": ..., "summary": "auto"} keeps a readable summary and replays reasoning items
    verbatim.
  * images as data-URL input_image parts with detail "original"; prompt_cache_key per prompt + tools; tool results as
    function_call_output items, then the observation as a user message;
  * a segment's preamble (task + decision log) goes as its one whole `text`: OpenAI
    caches by token prefix, not by block, and the log is append-only, so the earlier log is already a prefix of the
    next segment's preamble; context.py's `blocks` (cache cut points for Claude) are not sent as separate parts here,
    which keeps how the text renders unchanged.
"""

from __future__ import annotations

import os
import time
from typing import Any

from we_harness.providers.base import Provider, b64, provider_error, strip_images
from we_harness.types import ContinuationError, FatalProviderError, ModelTurn, RetryableError, ToolCall
from we_harness.tools import wire_schema


class OpenAIResponses(Provider):
    name = "openai_responses"

    def __init__(self, model: str, effort: str | None = "high", *, key_env: str = "OPENAI_API_KEY",
                 base_url: str | None = None, **kw):
        super().__init__(model, effort, **kw)
        import openai

        self._openai = openai
        key = os.environ.get(key_env)
        if not key:
            raise FatalProviderError(f"{key_env} is not set")
        self.client = openai.OpenAI(api_key=key, base_url=base_url, max_retries=0,
                                    timeout=self.timeout_s)
        custom = base_url is not None or bool(os.environ.get("OPENAI_BASE_URL"))
        self.path = "custom_endpoint" if custom else "api"

    def request(self, system, tools, messages) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "assistant":
                items.extend(m["raw"])
                continue
            for p in m["parts"]:
                if p["type"] == "tool_result":
                    items.append({"type": "function_call_output", "call_id": p["call_id"], "output": p["text"]})
            content = []
            for p in m["parts"]:
                if p["type"] == "text":
                    content.append({"type": "input_text", "text": p["text"]})
                elif p["type"] == "image":
                    # Preserve the original camera resolution across models.
                    content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64(p['jpeg'])}",
                                    "detail": "original"})
            if content:
                items.append({"role": "user", "content": content})
        body = {
            "model": self.model, "instructions": system, "input": items, "store": False,
            "include": ["reasoning.encrypted_content"], "tool_choice": "required", "parallel_tool_calls": True,
            "max_output_tokens": self.max_output_tokens,
            "tools": [{"type": "function", "name": t["name"], "description": t["description"],
                       "parameters": wire_schema(t["input_schema"]), "strict": True} for t in tools],
        }
        if self.effort:
            body["reasoning"] = {"effort": self.effort, "summary": "auto"}
        # Group requests with the same prompt and tool names under a stable cache key.
        import hashlib
        import json as _json

        sig = hashlib.sha256((system + _json.dumps([t["name"] for t in tools])).encode()).hexdigest()[:16]
        body["prompt_cache_key"] = f"we_harness-{sig}"
        return body

    def tamper_reasoning(self, raw_assistant):
        """Preflight only. Corrupt replayed reasoning items to exercise continuation failure handling."""
        out, hit = [], False
        for item in raw_assistant or []:
            it = dict(item)
            enc = it.get("encrypted_content")
            if it.get("type") == "reasoning" and isinstance(enc, str) and len(enc) > 16:
                mid = len(enc) // 2
                it["encrypted_content"] = enc[:mid] + ("A" * 8 if enc[mid:mid + 8] != "A" * 8 else "B" * 8) + enc[mid + 8:]
                hit = True
            out.append(it)
        return out if hit else None

    def complete(self, system, tools, messages, segment) -> ModelTurn:
        o = self._openai
        body = self.request(system, tools, messages)
        self._record("request", {"body": strip_images(body)})
        t0 = time.monotonic()
        try:
            resp = self.client.responses.create(**body)
        except (o.APIConnectionError, o.APITimeoutError, o.RateLimitError, o.InternalServerError) as e:
            raise RetryableError(provider_error(e)) from None
        except o.BadRequestError as e:
            msg = str(e)
            if "encrypted" in msg or "reasoning" in msg or "context_length" in msg:
                raise ContinuationError(f"{provider_error(e)}: continuation rejected") from None
            raise FatalProviderError(provider_error(e)) from None
        except o.APIStatusError as e:
            if e.status_code in (408, 409):       # as the Anthropic adapter (these ended the episode)
                raise RetryableError(provider_error(e)) from None
            raise FatalProviderError(provider_error(e)) from None
        latency = time.monotonic() - t0
        out = [item.model_dump(exclude_none=True) for item in resp.output]
        calls, texts, summ = [], [], []
        import json

        for item in resp.output:
            if item.type == "function_call":
                try:
                    args = json.loads(item.arguments or "{}")
                except ValueError:
                    args = {"__unparsable__": item.arguments}
                calls.append(ToolCall(item.call_id, item.name, args))
            elif item.type == "message":
                texts += [c.text for c in item.content if getattr(c, "type", "") == "output_text"]
            elif item.type == "reasoning":
                summ += [getattr(s, "text", "") or "" for s in (getattr(item, "summary", None) or [])]
        u = resp.usage
        itd = getattr(u, "input_tokens_details", None)
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cache_read_input_tokens": getattr(itd, "cached_tokens", 0) or 0,
                 # writes are billed apart (1.25x for the default 30 min) and not in cached_tokens
                 "cache_creation_input_tokens": getattr(itd, "cache_write_tokens", 0) or 0,
                 "reasoning_output_tokens": getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", 0) or 0,
                 # one meaning across providers: every input token; OpenAI's input_tokens already
                 # includes the cached ones
                 "input_tokens_total": u.input_tokens}
        self._record("response", {"body": resp.model_dump(exclude_none=True), "latency_s": latency})
        return ModelTurn(tool_calls=calls, text="\n".join(texts), thinking="\n\n".join(t for t in summ if t).strip(),
                         raw_assistant=out, usage=usage,
                         stop_reason=getattr(resp, "status", None), model_version=resp.model, latency_s=latency)
