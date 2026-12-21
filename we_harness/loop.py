"""The episode loop: observe -> one model call -> its tool calls -> reports.

A decision may hold several tool calls, at most one of which moves the robot; they run
in order, and a motion that is refused or stops early ends the decision (the calls after it are reported as not
executed). Before every observation the executor updates its height map from the head camera; before the first
decision the harness runs one `scan_scene` (not a decision).

Budgets: decisions (invalid and refused calls count), wall clock, per-call
timeout (in the provider). Retries: a RetryableError re-sends the SAME request
(up to `max_request_attempts`), never re-executes an action, and does not
count as a decision. A reply without valid tool calls counts as a
decision, nothing moves, and the next request says so; three in a row end the
episode as a behaviour failure. Outcome categories follow the design brief
§7.4 and never overwrite each other.
"""

from __future__ import annotations

import copy

import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from we_harness import tools as T
from we_harness.actions import Executor
from we_harness.backends.base import Backend
from we_harness.backends.contract import check_cameras, validate_snapshot
from we_harness.context import EpisodeContext
from we_harness.evidence import Evidence
from we_harness.prompt import state_text
from we_harness.providers.base import Provider
from we_harness.types import (ContinuationError, FatalProviderError, Observation, RetryableError, ToolCall,
                              ToolResult)



#: Require an explicit target. A missing value must never command a fully closed hand.
NEVER_FILLED = {"target"}


def _fill_left_out(schema: dict[str, Any], args: dict[str, Any]) -> None:
    """Normalize optional fields in non-strict calls, including objects inside arrays. Treat missing nullable
    fields and the string "null" as null. Use the executor's empty defaults for arrays, switches, choices with
    a "none" option and eligible numbers."""
    for kk, sch in (schema.get("properties") or {}).items():
        t = sch.get("type")
        if isinstance(t, list) and "null" in t and (kk not in args or args[kk] == "null"):
            args[kk] = None
        elif kk not in args and t == "boolean":
            args[kk] = False
        elif t == "array" and (kk not in args or args[kk] is None or args[kk] == "null"):
            args[kk] = []          # an array that is not nullable: left out or null means none
        elif kk not in args and t == "string" and "none" in (sch.get("enum") or []):
            args[kk] = "none"
        elif kk not in args and t == "number" and kk not in NEVER_FILLED:
            args[kk] = 0
        elif kk not in args and t == "object":
            args[kk] = {}          # its own fields filled below (e.g. move_both's orient: axis none, approach: 0 m)
        if isinstance(args.get(kk), dict) and (t == "object" or (isinstance(t, list) and "object" in t)):
            _fill_left_out(sch, args[kk])
        if isinstance(args.get(kk), list) and isinstance(sch.get("items"), dict) and sch["items"].get("properties"):
            for item in args[kk]:
                if isinstance(item, dict):
                    _fill_left_out(sch["items"], item)


#: stop reasons meaning the reply ran into its output limit (Anthropic max_tokens, Gemini MAX_TOKENS, OpenAI Responses
#: status incomplete -- its other reason, a content filter, is rare and the notice says only that nothing ran)
CUT_OFF = {"max_tokens", "incomplete"}


class TimeLimit(Exception):
    """The episode's time limit passed while a model request was on its way (the request is abandoned)."""


@dataclass
class Budget:
    #: None limits the episode by time alone.
    max_decisions: int | None = 60
    #: a HARD limit: at this time a model reply still on its way is dropped and no further tool
    #: call starts; a motion already under way finishes
    max_minutes: float = 30.0
    max_request_attempts: int = 6
    max_consecutive_invalid: int = 3
    #: Track failed requests and retry waits separately from the model's time budget. Exceeding this allowance ends the episode with infra_failure.
    max_api_trouble_minutes: float | None = 10.0


@dataclass
class EpisodeResult:
    outcome: str                      # model_done | gave_up | over_budget | safety_stop | infra_failure | behaviour_failure | operator_stop
    reason: str
    decisions: int
    usage: dict[str, int] = field(default_factory=dict)
    restarts: int = 0
    segments: int = 0
    claim: str | None = None


class Episode:
    def __init__(self, *, task: str, provider: Provider, backend: Backend, executor: Executor, system: str,
                 tools: list[dict[str, Any]], context: EpisodeContext, budget: Budget, evidence: Evidence):
        self.task, self.provider, self.backend, self.ex = task, provider, backend, executor
        self.system, self.tools, self.ctx, self.budget, self.ev = system, tools, context, budget, evidence
        self.by_name = {t["name"]: t for t in tools}
        self.usage: dict[str, int] = {}
        self.t0 = time.time()
        #: Stop after this many decisions without changing the model-visible budget (preflight only).
        self.stop_after: int | None = None
        #: Resuming an episode stopped by an infrastructure failure: the first decision
        #: number of this process and why it resumed; the context log and executor memory are loaded by the caller.
        self.first_decision = 1
        self.resume_reason = ""
        provider.evidence = evidence.model

    def _observe(self, decision: int, prefix: str = "") -> Observation:
        t0 = time.time()
        self.ex.decision = decision
        try:
            self.ex.refresh_scene(decision)
        except Exception as e:  # noqa: BLE001 - the map is information; a failed update is reported, not fatal
            self.ev.append("turns.jsonl", {"decision": decision, "scene_update_error": f"{type(e).__name__}: {e}"[:300]})
        snap = self.backend.snapshot()
        validate_snapshot(snap)
        check_cameras(snap)
        text = state_text(snap, decision, self.budget.max_decisions, self.elapsed(), self.budget.max_minutes * 60,
                          self.ex.state.points, self.ex.state.posture, self.ex)
        text = prefix + text
        from we_harness.overlays import mark_wrist_images

        shown = mark_wrist_images(snap, self.ex) if getattr(self, "mark_wrist", True) else list(snap.images)
        self.ev.frames(decision, shown, text)
        for raw in snap.images:                       # the raw wrist images too (the marked ones are what the model saw)
            if raw.camera.startswith("wrist"):
                self.ev.frames_extra(decision, f"{raw.camera}.raw.jpg", raw.jpeg)
        self.ex.frames[decision] = list(shown)
        recalled, self.ex.state.pending_recall = self.ex.state.pending_recall, []
        if recalled:
            # Save overlays and recalled images exactly as the model received them.
            listing = []
            for k, img in enumerate(recalled, 1):
                name = f"attached_{k:02d}.jpg"
                self.ev.frames_extra(decision, name, img.jpeg)
                listing.append({"file": name, "label": img.camera, "width": img.width, "height": img.height})
            self.ev.frames_extra(decision, "attached.json", json.dumps(listing, indent=1, ensure_ascii=False).encode())
        self.ev.append("trace.jsonl", {"decision": decision, "kind": "observe", "t_start": round(t0, 3), "t_end": round(time.time(), 3)})
        self._last_obs = Observation(decision, list(shown) + recalled, text, {"t": snap.t, "recalled": [i.camera for i in recalled]})
        return self._last_obs

    @property
    def deadline(self) -> float:
        """The wall time of the time limit (a resumed episode can set its start time and budget after construction)."""
        return self.t0 + self.budget.max_minutes * 60 + getattr(self, "api_trouble_s", 0.0)

    def elapsed(self) -> float:
        """The episode's own time: wall time since the start without the failed model requests and their waits."""
        return time.time() - self.t0 - getattr(self, "api_trouble_s", 0.0)

    def _complete(self):
        """Run provider.complete on a worker thread until the deadline. On timeout, disable its evidence
        writes, discard the late reply and raise TimeLimit."""
        box: dict[str, Any] = {}
        args = (self.system, self.tools, self.ctx.messages(), self.ctx.current.index)

        def work() -> None:
            try:
                box["turn"] = self.provider.complete(*args)
            except BaseException as e:  # noqa: BLE001 - handed to the episode's thread
                box["error"] = e

        th = threading.Thread(target=work, daemon=True, name="model-request")
        th.start()
        th.join(max(0.0, self.deadline - time.time()))
        if th.is_alive():
            self.provider.evidence = None
            raise TimeLimit
        if "error" in box:
            raise box["error"]
        return box["turn"]

    def _call(self, decision: int):
        last: Exception | None = None
        for attempt in range(1, self.budget.max_request_attempts + 1):
            if time.time() >= self.deadline:
                raise TimeLimit
            t0 = time.time()
            try:
                turn = self._complete()
                self.ev.append("trace.jsonl", {"decision": decision, "kind": "model", "attempt": attempt,
                                               "t_start": round(t0, 3), "t_end": round(time.time(), 3),
                                               "calls": [c.name for c in turn.tool_calls], "usage": turn.usage})
                return turn, attempt
            except RetryableError as e:
                t1 = time.time()
                wait = min(30.0, 2.0 * attempt)
                self.api_trouble_s = getattr(self, "api_trouble_s", 0.0) + (t1 - t0) + wait    # the limit moves back by it
                self.ev.append("trace.jsonl", {"decision": decision, "kind": "model", "attempt": attempt, "t_start": round(t0, 3),
                                               "t_end": round(t1, 3), "error": str(e)[:200], "wait_s": wait,
                                               "paused_s": round(self.api_trouble_s, 1)})
                last = e
                self.ev.append("turns.jsonl", {"decision": decision, "retry": attempt, "error": str(e)})
                cap = self.budget.max_api_trouble_minutes
                if cap is not None and self.api_trouble_s >= cap * 60:
                    raise FatalProviderError(f"the model interface failed for {self.api_trouble_s / 60:.1f} min in this "
                                             f"episode (limit {cap:g} min): {e}")
                time.sleep(wait)
            except TimeLimit:
                self.ev.append("trace.jsonl", {"decision": decision, "kind": "model", "attempt": attempt, "t_start": round(t0, 3),
                                               "t_end": round(time.time(), 3), "abandoned": "time limit"})
                self.ev.append("turns.jsonl", {"decision": decision, "abandoned_at_time_limit": True, "attempt": attempt})
                raise
        raise FatalProviderError(f"request failed {self.budget.max_request_attempts} times: {last}")

    def _invalid(self, calls: list[ToolCall]) -> str:
        if not calls:
            return "no tool call"
        if len(calls) > T.MAX_CALLS_PER_DECISION:
            return f"{len(calls)} tool calls; at most {T.MAX_CALLS_PER_DECISION} per decision"
        # Several previews can share a decision with one physical motion.
        moving = [c.name for c in calls if c.name not in T.NON_MOVING
                  and not (isinstance(c.arguments, dict) and c.arguments.get("dry_run") is True)]
        if len(moving) > 1:
            return f"{len(moving)} calls that move the robot ({', '.join(moving)}); at most one per decision"
        for k, c in enumerate(calls):
            if c.name not in self.by_name:
                return f"unknown tool `{c.name}`; available: {', '.join(self.by_name)}"
            if c.name in ("done", "give_up") and k != len(calls) - 1:
                return f"`{c.name}` must be the last call of a decision"
            if c.name in T.CLAUDE_NON_STRICT and isinstance(c.arguments, dict):
                # sent non-strict to Claude, which may leave out a nullable field or write it as the string "null"
                # both mean null where the field may be null. The model's own arguments are kept
                # for the record
                raw = copy.deepcopy(c.arguments)
                _fill_left_out(self.by_name[c.name]["input_schema"], c.arguments)
                if raw != c.arguments:
                    self.__dict__.setdefault("_as_sent", {})[c.id] = raw
            why = T.validate(self.by_name[c.name], c.arguments)
            if why:
                return why
        return ""

    def _execute(self, calls: list[ToolCall]) -> list[ToolResult]:
        """The calls in order; a motion that is refused, would be refused, or stops early ends the decision."""
        results: list[ToolResult] = []
        stopped = ""
        for c in calls:
            if not stopped and time.time() >= self.deadline:
                stopped = "the episode's time limit has passed"       # no call starts after the limit
            if stopped:
                results.append(ToolResult(c.id, c.name, False, {"not_executed": stopped},
                                          f"{c.name}: NOT EXECUTED ({stopped})"))
                continue
            t0 = time.time()
            log = getattr(self.backend, "motion_log", None)
            n0 = len(log) if log is not None else 0
            r = self.ex.run(c, self.ctx.set_memo)
            rep = r.report or {}
            windows = log[n0:] if log is not None else []
            self.ev.append("trace.jsonl", {"decision": self._decision, "kind": "tool", "name": c.name,
                                           "moving": c.name not in T.NON_MOVING and not (c.arguments or {}).get("dry_run"),
                                           "t_start": round(t0, 3), "t_end": round(time.time(), 3), "ok": r.ok,
                                           **({"stop": rep["stop"]} if "stop" in rep else {}),
                                           **({"motion": windows} if windows else {})})
            results.append(r)
            if r.terminal:
                break
            if c.name not in T.NON_MOVING and not (c.arguments or {}).get("dry_run"):
                rep = r.report or {}
                if not r.ok or rep.get("would_be_refused") or rep.get("stop") not in (None, "arrived"):
                    stopped = f"an earlier call in this decision, {c.name}, did not complete"
        return results

    def _auto_scan(self, decision: int) -> str:
        """The harness's scan before the first decision: its report opens the first observation."""
        if getattr(self.ex, "hm", None) is None or "scan_scene" not in self.by_name:
            return ""
        from we_harness.actions import render

        self.ex.decision = decision - 1
        t0 = time.time()
        try:
            rep = self.ex.scan_scene({})
        except Exception as e:  # noqa: BLE001
            rep = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
        self.ev.append("turns.jsonl", {"decision": decision - 1, "auto": "scan_scene", "report": rep})
        self.ev.append("trace.jsonl", {"decision": decision - 1, "kind": "tool", "name": "scan_scene", "auto": True,
                                       "moving": False, "t_start": round(t0, 3), "t_end": round(time.time(), 3),
                                       "ok": bool(rep.get("ok"))})
        return f"SCENE SCAN (run by the harness before decision {decision}; not one of your decisions): {render('scan_scene', rep)}\n"

    def run(self) -> EpisodeResult:
        """Run an episode. On Ctrl-C, save the result as operator_stop."""
        self._decision = self.first_decision
        self._as_sent: dict[str, Any] = {}
        try:
            return self._run()
        except KeyboardInterrupt:
            return self._end("operator_stop", "stopped by the operator (Ctrl-C)", max(0, self._decision - 1))
        except Exception as e:  # noqa: BLE001 - observation failures include collector timeouts
            # Preserve the evidence for a possible resume.
            return self._end("infra_failure", f"{type(e).__name__}: {e}"[:300], max(0, self._decision - 1))

    def _run(self) -> EpisodeResult:
        decision = self.first_decision
        self._decision = decision
        scan = self._auto_scan(decision)
        self.ctx.begin(self._observe(decision, prefix=scan), reason="start" if decision == 1 else f"resumed:{self.resume_reason}")
        invalid_streak = 0
        while True:
            if self.stop_after is not None and decision > self.stop_after:
                return self._end("operator_stop", f"stopped after {self.stop_after} decisions (preflight)", decision - 1)
            if self.budget.max_decisions is not None and decision > self.budget.max_decisions:
                return self._end("over_budget", f"{self.budget.max_decisions} decisions used", decision - 1)
            if time.time() >= self.deadline:
                return self._end("over_budget", f"{self.budget.max_minutes} minutes used", decision - 1)
            try:
                turn, attempts = self._call(decision)
            except TimeLimit:
                return self._end("over_budget", f"{self.budget.max_minutes} minutes used (a model request on its way "
                                                f"at the limit was abandoned)", decision - 1)
            except ContinuationError as e:
                # Reuse the observation to preserve recalled images and overlays while the robot stays still.
                obs = (self._last_obs if getattr(self, "_last_obs", None) is not None
                       and self._last_obs.decision == decision else self._observe(decision))
                if not self.ctx.restart_after_error(obs, str(e)):
                    return self._end("infra_failure", f"continuation failed after {self.ctx.restarts_on_error} restarts: {e}", decision - 1)
                continue
            except FatalProviderError as e:
                return self._end("infra_failure", str(e), decision - 1)
            for k, v in turn.usage.items():
                self.usage[k] = self.usage.get(k, 0) + v
            why = self._invalid(turn.tool_calls)
            if why:
                invalid_streak += 1
                # every tool_use is answered (the providers require a result for each)
                results = [ToolResult(c.id, c.name, False, {"invalid": why},
                                      f"INVALID, nothing was executed: {why}. Respond with valid tool calls "
                                      f"(at most one that moves the robot).") for c in turn.tool_calls]
            else:
                invalid_streak = 0
                try:
                    results = self._execute(turn.tool_calls)
                except Exception as e:  # noqa: BLE001 - e.g. the collector timed out: end the episode, keep the record
                    self.ev.append("turns.jsonl", {"decision": decision, "calls": [{"name": c.name, "arguments": c.arguments}
                                                                                  for c in turn.tool_calls],
                                                   "error": f"{type(e).__name__}: {e}"[:500]})
                    return self._end("infra_failure", f"tool calls raised {type(e).__name__}: {e}"[:300], decision)
            self.ev.append("turns.jsonl", {
                "decision": decision, "segment": self.ctx.current.index, "attempts": attempts,
                "calls": [{"id": c.id, "name": c.name, "arguments": c.arguments,
                           **({"arguments_as_sent": self._as_sent[c.id]} if c.id in getattr(self, "_as_sent", {}) else {})}
                          for c in turn.tool_calls],
                "text": turn.text[:2000], **({"thinking": turn.thinking} if turn.thinking else {}), "invalid": why or None,
                "results": [{"name": r.name, "ok": r.ok, "report": r.report} for r in results],
                "usage": turn.usage, "latency_s": round(turn.latency_s, 2), "model_version": turn.model_version,
                "stop_reason": turn.stop_reason})
            self.ctx.record(turn, results, decision)
            # what a resume needs if the infrastructure fails before the next decision
            # elapsed_s: the episode's own time (failed model requests not counted), what a resume carries on from
            self.ev.write_json("resume_point.json", {"after_decision": decision, "elapsed_s": round(self.elapsed(), 1),
                                                     "log": self.ctx.log, "memo": self.ctx.memo,
                                                     "executor": self.ex.export_state()})
            term = next((r for r in results if r.terminal), None)
            if term is not None:
                kind = {"done": "model_done", "give_up": "gave_up"}[term.terminal]
                return self._end(kind, term.text, decision, claim=term.report.get("claim") or term.report.get("reason"))
            if self.ex.state.safety_stopped:
                return self._end("safety_stop", " | ".join(r.text for r in results) if results else "safety gate latched", decision)
            if invalid_streak >= self.budget.max_consecutive_invalid:
                return self._end("behaviour_failure", f"{invalid_streak} invalid replies in a row: {why}", decision)
            if time.time() >= self.deadline:      # the limit passed during this decision: no further observation
                return self._end("over_budget", f"{self.budget.max_minutes} minutes used", decision)
            decision += 1
            self._decision = decision
            obs = self._observe(decision)
            if why and not turn.tool_calls:
                if str(turn.stop_reason or "").lower() in CUT_OFF:
                    # say that the reply ran into the output limit, not only that it had no call
                    lim = getattr(self.provider, "max_output_tokens", None)
                    obs.state_text = ("YOUR LAST REPLY WAS CUT OFF AT THE OUTPUT LIMIT"
                                      + (f" ({lim} tokens, thinking included)" if lim else "")
                                      + " BEFORE ANY TOOL CALL; nothing was executed and that reasoning is not kept. "
                                      f"Respond with tool calls.\n{obs.state_text}")
                else:
                    obs.state_text = f"YOUR LAST REPLY HAD NO TOOL CALL; nothing was executed. Respond with tool calls.\n{obs.state_text}"
            self.ctx.advance(obs)

    def _end(self, outcome: str, reason: str, decisions: int, claim: str | None = None) -> EpisodeResult:
        res = EpisodeResult(outcome, reason, decisions, self.usage, self.ctx.restarts_on_error, len(self.ctx.segments), claim)
        for e in self.ctx.events:
            self.ev.append("context.jsonl", e)
        self.ev.write_json("result.json", {**res.__dict__, "elapsed_s": round(time.time() - self.t0, 1),
                                           # failed model requests and their waits, not counted toward the limit
                                           "model_interface_paused_s": round(getattr(self, "api_trouble_s", 0.0), 1),
                                           "judged_by_person": None,
                                           "note": "model_done is the model's claim; success is judged by a person"})
        return res
