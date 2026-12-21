"""Provider-neutral records that flow through one episode."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Image:
    camera: str
    jpeg: bytes
    width: int | None = None
    height: int | None = None


@dataclass
class Observation:
    """What the model is shown at the start of a decision."""

    decision: int                     # 1-based index of the decision this precedes
    images: list[Image]
    state_text: str                   # rendered by the harness (context.render_state)
    state: dict[str, Any]             # structured, for evidence and tools


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelTurn:
    """One model response, normalised. `raw_assistant` is the provider's own
    assistant content, replayed verbatim on later turns (thinking blocks,
    reasoning items, thought signatures live there)."""

    tool_calls: list[ToolCall]
    text: str
    raw_assistant: Any
    usage: dict[str, int] = field(default_factory=dict)
    stop_reason: str | None = None
    model_version: str | None = None
    request_id: str | None = None
    latency_s: float = 0.0
    # the provider's readable reasoning summary: Claude's summarized
    # thinking, OpenAI's reasoning summary, Gemini's thought summary. Recorded in turns.jsonl; never sent to the model
    # by the harness (each provider replays its own raw content, see raw_assistant)
    thinking: str = ""


@dataclass
class ToolResult:
    """The execution report returned to the model for one tool call."""

    call_id: str
    name: str
    ok: bool                          # executed as asked (False = refused or failed)
    report: dict[str, Any]            # structured; rendered to text for the model
    text: str = ""                    # the model-facing rendering
    terminal: str | None = None       # "done" | "give_up" when the episode ends here


class ProviderError(Exception):
    """Base for adapter errors."""


class RetryableError(ProviderError):
    """Network, 429, 5xx, timeout: retry the same request (not a decision)."""


class ContinuationError(ProviderError):
    """The conversation cannot be continued (invalid reasoning replay,
    thinking signature rejected, context overflow): restart the conversation."""


class FatalProviderError(ProviderError):
    """Auth, region, bad request: stop the episode as an infrastructure failure."""
