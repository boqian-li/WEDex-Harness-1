"""Model adapters. `make(config)` builds one from a model config dict."""

from __future__ import annotations

from typing import Any


def make(cfg: dict[str, Any], *, deployment: dict[str, Any] | None = None):
    """Merge the selected local transport without overriding experiment settings."""
    options = {} if deployment is None else deployment
    allowed = {
        "anthropic_messages": {"platform", "region", "model_id", "base_url"},
        "openai_responses": {"base_url"},
        "gemini": {"location"},
        "gemini_vertex": {"location"},
    }
    if not isinstance(options, dict) or set(options) - allowed.get(cfg["provider"], set()):
        raise ValueError("Unexpected local deployment setting")
    cfg = {**cfg, **options}
    kind = cfg["provider"]
    common = {k: cfg[k] for k in ("max_output_tokens", "timeout_s") if k in cfg}
    if kind == "anthropic_messages":
        from we_harness.providers.anthropic_messages import AnthropicMessages

        platform = cfg.get("platform", "anthropic")
        if platform == "bedrock" and not all(cfg.get(k) for k in ("model_id", "region")):
            raise ValueError("Set model_id and region in a local deployment file")
        if platform == "anthropic" and any(cfg.get(k) for k in ("base_url", "region", "model_id")):
            raise ValueError("Select a matching platform explicitly")
        if platform == "bedrock" and len(common) < 2:
            from .base import request_limits

            tokens, seconds = request_limits(cfg["model"], cfg.get("effort"))
            common.setdefault("max_output_tokens", tokens)
            common.setdefault("timeout_s", seconds)
        return AnthropicMessages(cfg.get("model_id", cfg["model"]), cfg.get("effort"), platform=platform,
                                 region=cfg.get("region"),
                                 base_url=cfg.get("base_url"), **common)
    if kind == "openai_responses":
        from we_harness.providers.openai_responses import OpenAIResponses

        return OpenAIResponses(cfg["model"], cfg.get("effort"), base_url=cfg.get("base_url"), **common)
    if kind in ("gemini", "gemini_vertex"):
        from we_harness.providers.gemini_vertex import GeminiVertex

        return GeminiVertex(cfg["model"], cfg.get("effort"), location=cfg.get("location", "global"), **common)
    raise ValueError(f"unknown provider {kind}")
