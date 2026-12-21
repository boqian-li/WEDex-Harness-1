"""A deterministic provider for tests and offline runs: replays a list of
tool calls (or a callable that sees the messages)."""

from __future__ import annotations

from typing import Any, Callable

from we_harness.providers.base import Provider
from we_harness.types import ModelTurn, ToolCall


class Scripted(Provider):
    name = "scripted"
    path = "none"

    def __init__(self, script: list[tuple[str, dict[str, Any]]] | Callable[[list[dict[str, Any]]], tuple[str, dict]],
                 **kw):
        super().__init__("scripted", None, **kw)
        self.script = script
        self.i = 0
        self.seen: list[list[dict[str, Any]]] = []

    def complete(self, system, tools, messages, segment) -> ModelTurn:
        self.seen.append([dict(m) for m in messages])
        if callable(self.script):
            step = self.script(messages)
        else:
            step = ("give_up", {"reason": "script ended"}) if self.i >= len(self.script) else self.script[self.i]
        self.i += 1
        # one (name, args), or a list of them: several tool calls in one decision
        calls = step if isinstance(step, list) else [step]
        out = [ToolCall(f"s{self.i}.{k}", name, args) for k, (name, args) in enumerate(calls) if name is not None]
        self._record("request", {"messages": len(messages), "segment": segment})
        return ModelTurn(tool_calls=out, text="", raw_assistant=[{"type": "scripted", "calls": [[n, a] for n, a in calls]}],
                         usage={"input_tokens": 0, "output_tokens": 0})
