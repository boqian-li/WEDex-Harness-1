"""Context management, identical for every model.

The conversation is a sequence of *segments*. Inside a segment it is strictly
append-only: earlier messages are never edited (prompt caches stay valid, and
providers that bind reasoning to the exact history — Claude's preserved
thinking, OpenAI encrypted reasoning items, Gemini thought signatures — keep
working). A new segment starts

  * every `segment_decisions` decisions  (this is what bounds the images: a
    segment holds at most that many observations), or
  * on a continuation error from the provider (at most `max_restarts` such
    restarts per episode), or
  * when the provider reports the context is near its limit.

A new segment's first user message carries, verbatim and in this order: the
task, the full text log of every earlier decision (tool call arguments, the fields
given as nothing left out, and the execution report as the model saw it — never a
model-written summary), the
latest memo, and the current observation (state text + images). Reasoning does
not cross a segment boundary; text history always does.

System prompt and tools are fixed for the episode and sent on every request
(first in the prefix, so caches can hit).

The first user message stores its preamble as one text part and as fixed cache blocks. Both representations
carry the same text, so `"".join(blocks) == text`, in this order:

  1. "TASK: ...\n"                         the same bytes in every segment;
  2. the log, append-only: each segment start adds ONE block with the entries
     logged since the previous start (the first one also carries the "EARLIER
     DECISIONS" header); a block, once cut, is never re-chunked, so every
     earlier log block is a byte-identical prefix of every later segment;
  3. the tail that changes: restart note + "MEMO: ...".

`stable_blocks` counts the leading blocks of 1-2. Providers with block-level
prompt caching (Claude) send the blocks as separate content blocks with a cache
breakpoint after the last stable one, so a rotation writes only its new log
block; providers that take the text whole (or cache by token prefix) use `text`.
The cut points are in the evidence (context.jsonl, `log_blocks`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from we_harness.types import ModelTurn, Observation, ToolResult

MEMO_MAX_CHARS = 2000


def _given(x: Any) -> Any:
    """A call's arguments for the log without the fields given as nothing (null, [], {}, ""), at any depth; false and 0
    stay (they are values)."""
    if isinstance(x, dict):
        out = {k: _given(v) for k, v in x.items()}
        return {k: v for k, v in out.items() if v not in (None, "", [], {})}
    if isinstance(x, list):
        return [_given(v) for v in x]
    return x


@dataclass
class ContextConfig:
    segment_decisions: int = 3
    max_restarts: int = 2            # continuation-error restarts per episode
    memo_max_chars: int = MEMO_MAX_CHARS


@dataclass
class Segment:
    index: int
    reason: str                       # "start" | "rotation" | "continuation_error:<...>"
    first_decision: int
    messages: list[dict[str, Any]] = field(default_factory=list)
    decisions: int = 0


class EpisodeContext:
    def __init__(self, task: str, config: ContextConfig | None = None):
        self.task = task
        self.config = config or ContextConfig()
        self.memo = ""
        self.log: list[str] = []          # one text entry per finished decision
        self.segments: list[Segment] = []
        self.restarts_on_error = 0
        #: end index (exclusive) into `log` of every log block cut so far; append-only (see the module doc)
        self.log_cuts: list[int] = []
        self.events: list[dict[str, Any]] = []   # evidence: segment starts, memo versions
        #: Fixed material placed first in every segment's first user message (same bytes all run,
        #: so it stays in the cacheable prefix): e.g. the posture reference sheet.
        self.reference_parts: list[dict[str, Any]] = []

    # ── the provider-neutral message list for the current request ─────────

    @property
    def current(self) -> Segment:
        return self.segments[-1]

    def messages(self) -> list[dict[str, Any]]:
        return self.current.messages

    # ── building ──────────────────────────────────────────────────────────

    def begin(self, observation: Observation, reason: str = "start") -> None:
        """Open a segment whose first user message rebuilds the task state."""
        seg = Segment(index=len(self.segments), reason=reason, first_decision=observation.decision)
        self._cut_log()
        blocks, stable = self._preamble_blocks(reason)
        parts: list[dict[str, Any]] = list(self.reference_parts) + [
            {"type": "text", "text": "".join(blocks), "blocks": blocks, "stable_blocks": stable}]
        parts += self._observation_parts(observation)
        seg.messages.append({"role": "user", "parts": parts})
        self.segments.append(seg)
        self.events.append({"event": "segment", "index": seg.index, "reason": reason,
                            "decision": observation.decision, "log_entries": len(self.log),
                            "log_blocks": list(self.log_cuts)})

    def record(self, turn: ModelTurn, results: list[ToolResult], decision: int) -> None:
        """Append the model's turn and log the decision (results become part of
        the NEXT user message, together with the next observation)."""
        self.current.messages.append({"role": "assistant", "raw": turn.raw_assistant,
                                      "tool_calls": turn.tool_calls, "text": turn.text})
        self.current.decisions += 1
        calls = "; ".join(f"{c.name}({json.dumps(_given(c.arguments), ensure_ascii=False)})" for c in turn.tool_calls) \
            or "(no tool call)"
        reports = " | ".join(r.text for r in results) or "(nothing executed)"
        self.log.append(f"[decision {decision}] {calls} -> {reports}")
        self._pending = results

    def advance(self, observation: Observation) -> str:
        """Add the tool results and the new observation; rotate the segment if
        it is full. Returns 'continue' or 'rotated'."""
        results = getattr(self, "_pending", [])
        self._pending = []
        if self.current.decisions >= self.config.segment_decisions:
            self.begin(observation, reason="rotation")
            return "rotated"
        parts = [{"type": "tool_result", "call_id": r.call_id, "name": r.name, "text": r.text, "is_error": not r.ok}
                 for r in results]
        parts += self._observation_parts(observation)
        self.current.messages.append({"role": "user", "parts": parts})
        return "continue"

    def restart_after_error(self, observation: Observation, why: str) -> bool:
        """Continuation failed: rebuild from the log. False when the episode's
        restart budget is spent (the caller then stops as infra failure)."""
        if self.restarts_on_error >= self.config.max_restarts:
            return False
        self.restarts_on_error += 1
        self._pending = []
        self.begin(observation, reason=f"continuation_error:{why[:120]}")
        return True

    def set_memo(self, text: str) -> str:
        text = text[: self.config.memo_max_chars]
        self.memo = text
        self.events.append({"event": "memo", "chars": len(text), "text": text})
        return text

    # ── rendering ─────────────────────────────────────────────────────────

    LOG_HEADER = "EARLIER DECISIONS (verbatim log; images of earlier decisions are not repeated):"
    RESTART_NOTE = "(The conversation was restarted from this log; continue from the current state below.)"

    def _cut_log(self) -> None:
        """At a segment start: one new log block for the entries logged since the last cut (none if nothing new).
        The log only grows; a caller that replaced it with a shorter one (preflight) keeps the cuts that still fit."""
        self.log_cuts = [c for c in self.log_cuts if c <= len(self.log)]
        if len(self.log) > (self.log_cuts[-1] if self.log_cuts else 0):
            self.log_cuts.append(len(self.log))

    def _preamble_blocks(self, reason: str) -> tuple[list[str], int]:
        """The preamble cut into blocks (module doc) and how many leading blocks are stable. Joined, the blocks are
        exactly the text the single-block preamble had (`TASK`, blank line, header + one line per entry, blank line,
        restart note, blank line, `MEMO`)."""
        blocks = [f"TASK: {self.task}\n"]
        start = 0
        for end in self.log_cuts:
            chunk = "".join(entry + "\n" for entry in self.log[start:end])
            blocks.append((f"\n{self.LOG_HEADER}\n" if start == 0 else "") + chunk)
            start = end
        stable = len(blocks)
        tail = f"\n{self.RESTART_NOTE}\n" if reason != "start" else ""
        blocks.append(tail + f"\nMEMO: {self.memo or '(empty)'}")
        return blocks, stable

    def _observation_parts(self, obs: Observation) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = [{"type": "text", "text": f"OBSERVATION before decision {obs.decision}:\n{obs.state_text}\nMEMO: {self.memo or '(empty)'}"}]
        for img in obs.images:
            parts.append({"type": "text", "text": f"[image: {img.camera}"
                          + (f", {img.width}x{img.height} px" if img.width else "") + "]"})
            parts.append({"type": "image", "camera": img.camera, "jpeg": img.jpeg})
        return parts
