"""Splitting the preamble into cache blocks must preserve the text the model reads."""

from __future__ import annotations

import copy
import json

from we_harness.context import ContextConfig, EpisodeContext
from we_harness.providers.anthropic_messages import AnthropicMessages
from we_harness.providers.openai_responses import OpenAIResponses
from we_harness.types import Image, ModelTurn, Observation, ToolCall, ToolResult


def _old_preamble(task: str, log: list[str], memo: str, reason: str) -> str:
    """Reference text for a single-block preamble."""
    lines = [f"TASK: {task}"]
    if log:
        lines.append("")
        lines.append("EARLIER DECISIONS (verbatim log; images of earlier decisions are not repeated):")
        lines += log
    if reason != "start":
        lines.append("")
        lines.append("(The conversation was restarted from this log; continue from the current state below.)")
    lines.append("")
    lines.append(f"MEMO: {memo or '(empty)'}")
    return "\n".join(lines)


def _obs(d: int) -> Observation:
    return Observation(d, [Image("ego_camera", b"\xff\xd8x" * 400)], f"state {d}", {})


def _preamble(ctx: EpisodeContext) -> dict:
    return next(p for p in ctx.messages()[0]["parts"] if p.get("blocks"))


def _run(decisions: int, segment_decisions: int = 3, memo_at: int | None = 2):
    """A context driven like the loop; returns it and the preamble part of every segment start."""
    ctx = EpisodeContext("put the corn in the bowl\n(second line)", ContextConfig(segment_decisions=segment_decisions))
    ctx.reference_parts = [{"type": "text", "text": "[image: posture reference sheet]"},
                           {"type": "image", "camera": "posture_reference_sheet", "jpeg": b"\xff\xd8ref"}]
    ctx.begin(_obs(1))
    starts = [(ctx.current.reason, list(ctx.log), ctx.memo, _preamble(ctx))]
    for d in range(1, decisions + 1):
        if d == memo_at:
            ctx.set_memo("bowl is left of the board")
        turn = ModelTurn([ToolCall(f"c{d}", "note", {"text": f"step {d}", "empty": None})], "", [{"type": "x"}])
        ctx.record(turn, [ToolResult(f"c{d}", "note", True, {}, f"note: ok {d}\nsecond line")], d)
        if ctx.advance(_obs(d + 1)) == "rotated":
            starts.append((ctx.current.reason, list(ctx.log), ctx.memo, _preamble(ctx)))
    return ctx, starts


def _anthropic() -> AnthropicMessages:
    p = object.__new__(AnthropicMessages)
    p.model, p.max_output_tokens, p.effort = "test-model", 1000, "medium"
    return p


def _openai() -> OpenAIResponses:
    p = object.__new__(OpenAIResponses)
    p.model, p.max_output_tokens, p.effort = "test-model", 1000, "medium"
    return p


def _breakpoints(body: dict) -> int:
    n = 1 if "cache_control" in body else 0
    s = json.dumps({k: v for k, v in body.items() if k != "cache_control"})
    return n + s.count('"cache_control"')


def test_joined_blocks_are_exactly_the_old_preamble_text():
    ctx, starts = _run(10)
    assert len(starts) == 4
    for reason, log, memo, part in starts:
        assert part["text"] == "".join(part["blocks"]) == _old_preamble(ctx.task, log, memo, reason)
    # restart with an empty log, and a continuation restart mid-segment
    c = EpisodeContext("t")
    c.begin(_obs(1))
    assert c.restart_after_error(_obs(1), "bad signature")
    assert _preamble(c)["text"] == _old_preamble("t", [], "", "continuation_error:bad signature")
    assert _preamble(c)["stable_blocks"] == 1, "only the task block is stable before any decision"


def test_log_blocks_are_append_only_one_block_per_segment_start():
    ctx, starts = _run(10)
    prev = None
    for k, (_, _, _, part) in enumerate(starts):
        stable = part["blocks"][: part["stable_blocks"]]
        assert part["stable_blocks"] == 1 + k, "TASK + one log block per rotation"
        if prev is not None:
            assert stable[: len(prev)] == prev, "earlier blocks are a byte-identical prefix"
            assert len(stable) == len(prev) + 1
        prev = stable
    assert all(b.endswith("\n") for b in prev), "every stable block ends a line"
    assert prev[1].startswith("\nEARLIER DECISIONS") and not any("EARLIER" in b for b in prev[2:])
    assert '"empty"' not in "".join(prev), "the log still leaves out fields given as nothing"
    seg_events = [e for e in ctx.events if e["event"] == "segment"]
    assert [e["log_blocks"] for e in seg_events] == [[], [3], [3, 6], [3, 6, 9]]


def test_restart_after_error_adds_a_block_only_for_new_entries():
    ctx, _ = _run(4)                   # rotated after 3, one decision into segment 1
    assert ctx.log_cuts == [3]
    assert ctx.restart_after_error(_obs(5), "invalid signature")
    part = _preamble(ctx)
    assert ctx.log_cuts == [3, 4] and part["stable_blocks"] == 3
    assert part["blocks"][-1].startswith("\n(The conversation was restarted")
    assert ctx.restart_after_error(_obs(5), "again")
    assert ctx.log_cuts == [3, 4], "nothing new logged: no new block"
    # a caller that sets a shorter log on a fresh context (preflight's rebuild) gets one block
    c = EpisodeContext("t")
    c.log = list(ctx.log[:2])
    c.restart_after_error(_obs(3), "x")
    assert c.log_cuts == [2] and _preamble(c)["text"] == _old_preamble("t", c.log, "", "continuation_error:x")


def _first_content(body: dict) -> list[dict]:
    return body["messages"][0]["content"]


def test_anthropic_sends_the_blocks_with_one_breakpoint_after_the_log():
    p = _anthropic()
    ctx, starts = _run(10)
    bodies = []
    for _, _, _, part in starts:
        msgs = [{"role": "user", "parts": [*ctx.reference_parts, part, {"type": "text", "text": "OBS"}]}]
        bodies.append(p.request("SYS", [], msgs))
    for body, (_, _, _, part) in zip(bodies, starts):
        content = _first_content(body)
        assert _breakpoints(body) == 3, "system + preamble + automatic (max 4)"
        marked = [i for i, b in enumerate(content) if "cache_control" in b]
        assert len(marked) == 1
        texts = [b["text"] for b in content if b["type"] == "text"]
        assert "".join(texts[1:-1]) == part["text"], "the model reads the same preamble text"
        assert content[marked[0]]["text"] == part["blocks"][part["stable_blocks"] - 1]
        assert content[-1]["text"] == "OBS" and "cache_control" not in content[-1]
    # the cached prefix of one rotation is byte-identical in the next (cache_control is not part of the prefix)
    for a, b in zip(bodies, bodies[1:]):
        cut = next(i for i, x in enumerate(_first_content(a)) if "cache_control" in x)
        strip = lambda blocks: [{k: v for k, v in x.items() if k != "cache_control"} for x in blocks]
        assert strip(_first_content(a)[: cut + 1]) == strip(_first_content(b)[: cut + 1])
        assert json.dumps(a["system"]) == json.dumps(b["system"]) and a["tools"] == b["tools"]


def test_anthropic_marks_only_the_first_message_and_keeps_later_turns_as_before():
    p = _anthropic()
    ctx, _ = _run(5)                   # segment 1 holds a start message + 2 decisions
    body = p.request("SYS", [], ctx.messages())
    assert _breakpoints(body) == 3
    later = [m for m in body["messages"][1:] if m["role"] == "user"]
    assert later and all(b.get("type") != "text" or "cache_control" not in b for m in later for b in m["content"])


def test_anthropic_falls_back_to_one_block_when_the_text_was_edited():
    p = _anthropic()
    ctx, _ = _run(4)
    msgs = copy.deepcopy(ctx.messages()[:1])
    part = next(x for x in msgs[0]["parts"] if x.get("blocks"))
    part["text"] += "\n(edited after the reply)"           # preflight's history-edit check
    content = _first_content(p.request("SYS", [], msgs))
    assert any(b.get("text") == part["text"] for b in content)
    assert _breakpoints(p.request("SYS", [], msgs)) == 2


def test_openai_input_keeps_the_whole_preamble_text_in_order():
    p = _openai()
    ctx, starts = _run(7)
    for _, _, _, part in starts:
        msgs = [{"role": "user", "parts": [*ctx.reference_parts, part, {"type": "text", "text": "OBS"}]}]
        content = p.request("SYS", [], msgs)["input"][0]["content"]
        assert [c["type"] for c in content] == ["input_text", "input_image", "input_text", "input_text"]
        assert content[2]["text"] == part["text"] and content[3]["text"] == "OBS"
    # the earlier preamble (up to its log) is a prefix of the later one
    a, b = starts[1][3], starts[2][3]
    assert b["text"].startswith("".join(a["blocks"][: a["stable_blocks"]]))
