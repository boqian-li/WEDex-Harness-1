"""The provider interface: one request in, one normalised `ModelTurn` out.

A provider turns the provider-neutral messages (context.py) into its own
wire format, calls the model, and normalises the answer. It never decides
anything about the robot. Every provider must:

  * send the system prompt and tool definitions unchanged on every request;
  * return tool calls in order for the episode loop to validate and execute;
  * replay its own earlier assistant content verbatim (`raw_assistant`);
  * raise RetryableError / ContinuationError / FatalProviderError (types.py);
  * hand every request body (secrets removed) and response to `evidence`.
"""

from __future__ import annotations

import base64
import json
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any, Callable

from we_harness import HARNESS_ROOT
from we_harness.types import ModelTurn


def provider_error(exc: Exception) -> str:
    """Summarize SDK errors without copying URLs, credentials or response bodies into traces."""
    status = getattr(exc, "status_code", None)
    label = type(exc).__name__
    return f"HTTP {status}: {label}" if isinstance(status, int) else label


@lru_cache(maxsize=32)
def request_limits(model: str, effort: str | None) -> tuple[int, float]:
    """Fill missing limits from the published presets, preferring the selected effort."""
    name = model.rsplit("/", 1)[-1]
    if ".claude-" in name:
        name = name.rsplit(".", 1)[-1]
    fallback = (32000, 300.0)
    if name == "scripted":
        return fallback
    for path in (HARNESS_ROOT / "configs/models").glob("*.json"):
        preset = json.loads(path.read_text(encoding="utf-8"))
        if preset["model"] != name:
            continue
        limits = preset["max_output_tokens"], preset["timeout_s"]
        if preset["effort"] == (effort or "high"):
            return limits
        if preset["effort"] == "high":
            fallback = limits
    return fallback


class Provider(ABC):
    #: "api" for the default service, "custom_endpoint" for a user-supplied client or endpoint, "none" for scripts.
    path: str = "api"
    name: str = "provider"

    def __init__(self, model: str, effort: str | None, *,
                 max_output_tokens: int | None = None, timeout_s: float | None = None):
        if max_output_tokens is None or timeout_s is None:
            tokens, seconds = request_limits(model, effort)
            if max_output_tokens is None:
                max_output_tokens = tokens
            if timeout_s is None:
                timeout_s = seconds
        self.model, self.effort = model, effort
        self.max_output_tokens, self.timeout_s = max_output_tokens, timeout_s
        self.evidence: Callable[[str, dict[str, Any]], None] | None = None

    @abstractmethod
    def complete(self, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]],
                 segment: int) -> ModelTurn:
        """Start a new conversation when the context segment changes."""

    def tamper_reasoning(self, raw_assistant: Any) -> Any | None:
        """Preflight only: a copy of this provider's own assistant content with the reasoning it replays
        (thinking signature, encrypted reasoning item, thought signature) corrupted, or None when the content
        carries no replayable reasoning. Lets the preflight check that a rejected replay surfaces as
        ContinuationError. Providers without replayable reasoning keep this default."""
        return None

    def describe(self) -> dict[str, Any]:
        return {"provider": self.name, "path": self.path, "model": self.model, "effort": self.effort,
                "max_output_tokens": self.max_output_tokens, "timeout_s": self.timeout_s}

    def _record(self, kind: str, payload: dict[str, Any]) -> None:
        if self.evidence is not None:
            self.evidence(kind, payload)


def b64(jpeg: bytes) -> str:
    return base64.b64encode(jpeg).decode("ascii")


def strip_images(obj: Any) -> Any:
    """A copy of a request body with base64 image data replaced by its size
    (evidence keeps images as files, not inline in every request)."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in ("data", "image_url") and isinstance(v, str) and len(v) > 1000:
                out[k] = f"<{len(v)} chars of base64 image data>"
            else:
                out[k] = strip_images(v)
        return out
    if isinstance(obj, list):
        return [strip_images(v) for v in obj]
    return obj
