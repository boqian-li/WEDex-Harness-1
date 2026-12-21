"""Build a model client from a benchmark preset and optional local settings."""

from __future__ import annotations

from typing import Any


def make(cfg: dict[str, Any], *, deployment: dict[str, Any] | None = None):
    """Keep transport options separate from model and protocol settings."""
    kind = cfg["provider"]
    options = {} if deployment is None else deployment
    allowed = {"base_url"} if kind == "openai_responses" else set()
    if not isinstance(options, dict) or set(options) - allowed:
        raise ValueError("Unexpected local deployment setting")
    if kind == "openai_responses" and "base_url" in cfg:
        options = {"base_url": cfg["base_url"], **options}
    if kind == "anthropic_messages":
        from .anthropic_messages import AnthropicMessages as Client
    elif kind == "openai_responses":
        from .openai_responses import OpenAIResponses as Client
    elif kind == "gemini":
        from .gemini import Gemini as Client
    else:
        raise ValueError(f"unknown provider {kind}")
    limits = {k: cfg[k] for k in ("max_output_tokens", "timeout_s") if k in cfg}
    return Client(cfg["model"], cfg.get("effort", "high"), **limits, **options)
