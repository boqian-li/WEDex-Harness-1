"""Claude through the Messages API (first-party, or Claude in Amazon Bedrock).

Protocol settings
  * thinking {type: adaptive}; depth by output_config.effort (Opus 5.5's
    default is medium, so effort is always set explicitly);
  * tool_choice is automatic to support models that reject forced tool use. The loop requires at least one
    call and allows at most one motion per decision.
  * assistant content (thinking blocks included) is replayed unchanged and the
    history is append-only (context.py), as preserved thinking requires;
  * prompt caching (3 of the 4 breakpoints): one on the system prompt (tools
    render before it, so both are cached); one after the last stable block of
    a segment's preamble (context.py: the task and the append-only decision
    log, sent as separate text blocks), so a rotation reads the earlier log
    from the cache and writes only its new log block. Each rotation adds one block within the 20-block
    lookback. Automatic caching covers the growing message prefix.
  * images as base64 JPEG blocks (Bedrock has no URL sources).

Bedrock: base_url https://bedrock-mantle.<region>.api.aws/anthropic, the
bearer token as api_key, model ids prefixed `anthropic.`.
"""

from __future__ import annotations

import os
import time
from typing import Any

from we_harness.providers.base import Provider, b64, provider_error, strip_images
from we_harness.types import ContinuationError, FatalProviderError, ModelTurn, RetryableError, ToolCall

_CONTINUATION_HINTS = ("thinking", "signature", "prompt is too long", "context")

#: JSON-Schema keywords strict tool use does not accept (only minItems 0/1 is allowed). They are moved into the
#: field's description on the wire, so the model still reads them, and enforced client-side by tools.validate()
#: (the loop validates every call). For example, strict array schemas only support minItems of 0 or 1.
_STRICT_UNSUPPORTED = ("minItems", "maxItems", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
                       "multipleOf", "minLength", "maxLength")


def strict_schema(schema):
    """A copy of a neutral tool schema that strict tool use accepts."""
    if isinstance(schema, list):
        return [strict_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: (v if k in ("enum", "required") else strict_schema(v)) for k, v in schema.items()
           if k not in _STRICT_UNSUPPORTED or (k == "minItems" and v in (0, 1) and "maxItems" not in schema)}
    lo, hi = schema.get("minItems"), schema.get("maxItems")
    notes = []
    if (lo not in (None, 0, 1) or hi is not None) and "minItems" not in out:
        notes.append(f"exactly {lo} items" if lo == hi else f"{lo or 0}..{hi if hi is not None else 'any'} items")
    for k, word in (("minimum", ">="), ("maximum", "<="), ("minLength", "length >="), ("maxLength", "length <=")):
        if k in schema:
            notes.append(f"{word} {schema[k]}")
    if notes:
        out["description"] = (schema.get("description", "") + f" ({'; '.join(notes)})").strip()
    types = out.get("type")
    if isinstance(types, list) and "null" in types and len(types) > 1:
        # nullable as anyOf (strict rejects an enum under a type list: "Enum value ... does not match declared type")
        rest = [t for t in types if t != "null"]
        inner = {k: v for k, v in out.items() if k != "description"}
        inner["type"] = rest[0] if len(rest) == 1 else rest
        if "enum" in inner:
            inner["enum"] = [v for v in inner["enum"] if v is not None]
        out = {"anyOf": [inner, {"type": "null"}], **({"description": out["description"]} if "description" in out else {})}
    return out


class AnthropicMessages(Provider):
    name = "anthropic_messages"

    def __init__(self, model: str, effort: str | None = "high", *, platform: str = "anthropic",
                 region: str | None = None, token_env: str = "AWS_BEARER_TOKEN_BEDROCK",
                 base_url: str | None = None, **kw):
        super().__init__(model, effort, **kw)
        import anthropic

        self._anthropic = anthropic
        self.platform, self.region = platform, region
        if platform not in ("bedrock", "anthropic"):
            raise ValueError(f"unknown platform {platform}")
        token = os.environ.get(token_env) if platform == "bedrock" else None
        if platform == "bedrock" and not token:
            raise FatalProviderError(f"{token_env} is not set")
        if platform == "bedrock" and not region:
            raise ValueError("A region is required for Bedrock")
        self.base_url = (base_url or f"https://bedrock-mantle.{region}.api.aws/anthropic") if region else None
        if platform == "bedrock":
            self.client = anthropic.Anthropic(base_url=self.base_url,
                                              api_key=token, max_retries=0, timeout=self.timeout_s)
        elif platform == "anthropic":
            self.client = anthropic.Anthropic(max_retries=0, timeout=self.timeout_s)
        self.path = "api"

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "platform": self.platform,
                "thinking": "adaptive, display summarized", "tool_choice": "auto (parallel tool use allowed)",
                "tool_schema": "Motion tools use strict schemas except move_palm and move_both. "
                               "Non-moving tools use non-strict schemas. tools.validate enforces local constraints."}

    def tamper_reasoning(self, raw_assistant):
        """Corrupt the signature of every thinking block (or the data of a redacted one)."""
        out, hit = [], False
        for block in raw_assistant or []:
            b = dict(block)
            if b.get("type") == "thinking" and b.get("signature"):
                b["signature"] = b["signature"][:-8] + ("A" * 8 if not b["signature"].endswith("A" * 8) else "B" * 8)
                hit = True
            elif b.get("type") == "redacted_thinking" and b.get("data"):
                b["data"] = b["data"][:-8] + "AAAAAAAA"
                hit = True
            out.append(b)
        return out if hit else None

    # ── wire format ───────────────────────────────────────────────────────

    def request(self, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]]) -> dict[str, Any]:
        from we_harness.tools import CLAUDE_NON_STRICT, wire_schema

        wire_tools = [{"name": t["name"], "description": t["description"],
                       "input_schema": strict_schema(wire_schema(t["input_schema"])), "strict": True}
                      if t["name"] not in CLAUDE_NON_STRICT else
                      {"name": t["name"], "description": t["description"], "input_schema": wire_schema(t["input_schema"])}
                      for t in tools]
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "tools": wire_tools,
            "tool_choice": {"type": "auto"},
            # display "summarized": a readable summary of the thinking for review; the default on
            # Opus 5.5 / Fable 5.2 is "omitted" (empty text). Visibility only: thinking and its billing are unchanged,
            # and the blocks are still replayed unchanged
            "thinking": {"type": "adaptive", "display": "summarized"},
            "messages": [self._message(m, cache_preamble=(i == 0)) for i, m in enumerate(messages)],
            "cache_control": {"type": "ephemeral"},
        }
        if self.effort:
            body["output_config"] = {"effort": self.effort}
        return body

    @staticmethod
    def _message(m: dict[str, Any], cache_preamble: bool = False) -> dict[str, Any]:
        if m["role"] == "assistant":
            return {"role": "assistant", "content": m["raw"]}
        content: list[dict[str, Any]] = []
        results = [p for p in m["parts"] if p["type"] == "tool_result"]
        for r in results:  # tool results first in the user turn
            content.append({"type": "tool_result", "tool_use_id": r["call_id"], "is_error": r["is_error"],
                            "content": [{"type": "text", "text": r["text"]}]})
        marked = False
        for p in m["parts"]:
            if p["type"] == "text":
                blocks = p.get("blocks")
                if blocks and "".join(blocks) == p["text"]:
                    # the preamble as separate blocks (same text joined); a breakpoint after its last stable block
                    # (only in a request's first message, at most once: 3 breakpoints with system + automatic)
                    stable = p.get("stable_blocks", 0)
                    for k, b in enumerate(blocks):
                        if not b:
                            continue
                        block: dict[str, Any] = {"type": "text", "text": b}
                        if cache_preamble and not marked and k == stable - 1:
                            block["cache_control"] = {"type": "ephemeral"}
                            marked = True
                        content.append(block)
                else:   # no cut points, or the text was changed after the cut (preflight's history-edit check)
                    content.append({"type": "text", "text": p["text"]})
            elif p["type"] == "image":
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64(p["jpeg"])}})
        return {"role": "user", "content": content}

    # ── call ──────────────────────────────────────────────────────────────

    def complete(self, system, tools, messages, segment) -> ModelTurn:
        a = self._anthropic
        body = self.request(system, tools, messages)
        self._record("request", {"body": strip_images(body)})
        t0 = time.monotonic()
        try:
            resp = self.client.messages.create(**body)
        except (a.APIConnectionError, a.APITimeoutError, a.RateLimitError, a.InternalServerError) as e:
            raise RetryableError(provider_error(e)) from None
        except a.BadRequestError as e:
            msg = str(getattr(e, "message", e))
            if any(h in msg.lower() for h in _CONTINUATION_HINTS):
                raise ContinuationError(f"{provider_error(e)}: continuation rejected") from None
            raise FatalProviderError(provider_error(e)) from None
        except a.APIStatusError as e:
            if e.status_code >= 500 or e.status_code in (408, 409, 429, 529):
                raise RetryableError(provider_error(e)) from None
            raise FatalProviderError(provider_error(e)) from None
        latency = time.monotonic() - t0
        raw = [b.model_dump(exclude_none=True) for b in resp.content]
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        text = "\n".join(b.text for b in resp.content if b.type == "text")
        thinking = "\n\n".join(getattr(b, "thinking", "") or "" for b in resp.content if b.type == "thinking").strip()
        u = resp.usage
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}
        # one meaning across providers: every input token, cached or not; Anthropic's
        # input_tokens leaves out the cache reads and writes, OpenAI's includes them
        usage["input_tokens_total"] = (usage["input_tokens"] + usage["cache_read_input_tokens"]
                                       + usage["cache_creation_input_tokens"])
        details = getattr(u, "output_tokens_details", None)
        if details is not None and getattr(details, "thinking_tokens", None) is not None:
            usage["thinking_tokens"] = details.thinking_tokens   # part of output_tokens, not extra
        self._record("response", {"body": resp.model_dump(exclude_none=True), "latency_s": latency})
        if resp.stop_reason == "refusal":
            raise FatalProviderError(f"model refused: {getattr(resp, 'stop_details', None)}")
        return ModelTurn(tool_calls=calls, text=text, thinking=thinking, raw_assistant=raw, usage=usage, stop_reason=resp.stop_reason,
                         model_version=resp.model, request_id=getattr(resp, "_request_id", None), latency_s=latency)
