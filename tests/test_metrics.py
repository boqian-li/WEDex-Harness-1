"""metrics.py on synthetic evidence (docs/metrics.md): written through the real `Evidence` writer, in the shapes loop.py and
the adapters record, so the file names and row formats are the harness's own. No model, robot or network."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import pytest

from we_harness import metrics as M
from we_harness.evidence import Evidence

#: A price table for the tests only (round numbers; the shipped table is checked in test_shipped_price_table).
PRICES = {"default_basis": "vendor_list", "entries": [
    {"id": "t/claude", "basis": "vendor_list", "platforms": ["anthropic", "bedrock"],
     "models": ["claude-opus-5-5", "anthropic.claude-opus-5-5"],
     "service_tiers": ["standard"], "input": 4.0, "output": 20.0, "cache_read": 0.4, "cache_write": {"5m": 5.0, "1h": 8.0},
     "cache_write_default_ttl": "5m", "verified": True, "date_checked": "2026-11-16", "sources": ["test"]},
    {"id": "t/claude@bedrock", "basis": "platform", "platforms": ["bedrock"], "models": ["anthropic.claude-opus-5-5"],
     "regions": ["us-east-1"], "service_tiers": ["standard"], "input": 4.4, "output": 22.0, "cache_read": 0.44,
     "cache_write": {"5m": 5.5, "1h": 8.8}, "cache_write_default_ttl": "5m", "verified": True, "date_checked": "2026-11-16",
     "sources": ["test"]},
    {"id": "t/astra", "basis": "vendor_list", "platforms": ["openai"], "models": ["gpt-6.2-astra"], "service_tiers": ["default"],
     "input": 10.0, "output": 50.0, "cache_read": 1.0, "cache_write": {"30m": 12.5, "12h": 25.0}, "cache_write_default_ttl": "30m",
     "long_context": {"above_input_tokens": 272000, "input": 20.0, "output": 75.0, "cache_read": 2.0,
                      "cache_write": {"30m": 25.0, "12h": 50.0}},
     "verified": True, "date_checked": "2026-11-16", "sources": ["test"]},
    {"id": "t/unverified", "basis": "vendor_list", "platforms": ["anthropic", "bedrock"], "models": ["anthropic.claude-fable-5-2"],
     "input": 8.0, "output": 40.0, "cache_read": 0.2, "cache_write": {"5m": 10.0}, "cache_write_default_ttl": "5m",
     "verified": False, "note": "not read from an official page", "date_checked": "2026-11-16", "sources": []},
    {"id": "t/platform-only", "basis": "platform", "platforms": ["bedrock"], "models": ["test-platform-only"],
     "input": 0.11, "output": 0.55, "cache_read": 0.011, "cache_write": {"5m": 0.14}, "cache_write_default_ttl": "5m",
     "verified": True, "date_checked": "2026-11-16", "sources": ["test"]},
]}

CLAUDE = {"provider": "anthropic_messages", "path": "api", "platform": "bedrock", "region": "us-east-1",
          "model": "anthropic.claude-opus-5-5", "effort": "high"}
ASTRA = {"provider": "openai_responses", "path": "api", "model": "gpt-6.2-astra", "effort": "high"}


def claude_usage(uncached, read, write, out, thinking=0, write_1h=0):
    return {"input_tokens": uncached, "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
            "cache_creation": {"ephemeral_5m_input_tokens": write - write_1h, "ephemeral_1h_input_tokens": write_1h},
            "output_tokens": out, "output_tokens_details": {"thinking_tokens": thinking}, "service_tier": "standard"}


def astra_usage(total, cached, write, out, reasoning=0):
    return {"input_tokens": total, "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": write},
            "output_tokens": out, "output_tokens_details": {"reasoning_tokens": reasoning}, "total_tokens": total + out}


class Run:
    """Writes one run directory the way an episode does: request/response files, trace and turn rows, result."""

    def __init__(self, root: Path, provider: dict, *, mode="run", resumed=None, name="20261116T000000-synthetic",
                 task="put the corn in the bowl", harness_file="harness.v2.json", **prov):
        self.dir = root / name
        self.ev = Evidence(self.dir)
        self.provider = provider
        self.claude = provider["provider"] == "anthropic_messages"
        self.clock = float(int(time.time()))      # the request files carry the real time; the synthetic clock runs ahead of it
        self.started = self.clock
        self.ev.write_json("provenance.json", {
            "schema": "we_harness.run.v0", "harness_version": "0.8.2", "started": self.started,
            "repository": {"commit": "abc", "branch": "x", "dirty": False}, "task": task,
            "label": "synthetic", "mode": mode, "provider": provider, "backend": {"backend": "replay"}, "resumed": resumed, **prov,
            "config": {"_path": "configs/x.json", "_harness_file": harness_file,
                       "harness": {"system_prompt": "prompts/system.v4.md", "budget": {"max_decisions": 60, "max_minutes": 30}}}})

    def _tick(self, s: float) -> tuple[float, float]:
        t0, self.clock = self.clock, self.clock + s
        return t0, self.clock

    def observe(self, decision: int, s: float = 2.0):
        t0, t1 = self._tick(s)
        self.ev.append("trace.jsonl", {"decision": decision, "kind": "observe", "t_start": t0, "t_end": t1})

    def failed_request(self, decision: int, attempt: int, s: float = 5.0, *, traced=True, retry_row=True, wait=2.0):
        """A request that got no response: a retryable error (traced, retry row), or a rejected/aborted one."""
        self.ev.model("request", {"body": {"model": self.provider["model"]}})
        t0, t1 = self._tick(s)
        if traced:
            self.ev.append("trace.jsonl", {"decision": decision, "kind": "model", "attempt": attempt, "t_start": t0,
                                           "t_end": t1, "error": "APIConnectionError: Connection error."})
        if retry_row:
            self.ev.append("turns.jsonl", {"decision": decision, "retry": attempt, "error": "APIConnectionError: Connection error."})
            self._tick(wait)

    def response(self, decision: int, usage: dict, latency: float, attempt: int = 1, calls=("move_palm",)):
        self.ev.model("request", {"body": {"model": self.provider["model"]}})
        body = ({"type": "message", "model": "claude-opus-5-5", "stop_reason": "tool_use", "usage": usage} if self.claude else
                {"object": "response", "model": "gpt-6.2-astra", "status": "completed", "service_tier": "default", "usage": usage})
        self.ev.model("response", {"body": body, "latency_s": latency})
        t0, t1 = self._tick(latency)
        self.ev.append("trace.jsonl", {"decision": decision, "kind": "model", "attempt": attempt, "t_start": t0, "t_end": t1,
                                       "calls": list(calls), "usage": {}})

    def turn_usage(self, usage: dict) -> dict:
        """The adapter's normalised usage, as turns.jsonl carries it."""
        if self.claude:
            return {k: usage[k] for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")}
        d = usage["input_tokens_details"]
        return {"input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"],
                "cache_read_input_tokens": d["cached_tokens"], "cache_creation_input_tokens": d["cache_write_tokens"]}

    def decision(self, decision: int, usage: dict, latency: float, *, calls=(("move_palm", True),), invalid=None,
                 segment=0, attempts=1, tool_s=3.0, observe=True):
        """One answered model turn taken as a decision. calls: (name, moving) pairs; invalid: the loop's reason."""
        if observe:
            self.observe(decision)
        self.response(decision, usage, latency, attempts, [n for n, _ in calls])
        results = []
        for name, moving in calls:
            if invalid:
                results.append({"name": name, "ok": False, "report": {"invalid": invalid}})
                continue
            t0, t1 = self._tick(tool_s)
            self.ev.append("trace.jsonl", {"decision": decision, "kind": "tool", "name": name, "moving": moving, "t_start": t0,
                                           "t_end": t1, "ok": True, **({"motion": [[t0 + 0.5, t1 - 0.5]]} if moving else {})})
            results.append({"name": name, "ok": True, "report": {}})
        self.ev.append("turns.jsonl", {
            "decision": decision, "segment": segment, "attempts": attempts,
            "calls": [{"id": f"c{decision}.{k}", "name": n, "arguments": {}} for k, (n, _) in enumerate(calls)], "text": "",
            "invalid": invalid, "results": results, "usage": self.turn_usage(usage), "latency_s": round(latency, 2),
            "model_version": "m", "stop_reason": "tool_use"})

    def end(self, outcome: str, reason: str, decisions: int, *, claim=None, restarts=0, segments=None, extra_s=0.0, elapsed=None):
        for e in segments or [{"event": "segment", "index": 0, "reason": "start", "decision": 1, "log_entries": 0}]:
            self.ev.append("context.jsonl", e)
        self._tick(extra_s)
        self.ev.write_json("result.json", {"outcome": outcome, "reason": reason, "decisions": decisions, "usage": {},
                                           "restarts": restarts, "segments": len(segments or [1]), "claim": claim,
                                           "elapsed_s": round(self.clock - self.started, 1) if elapsed is None else elapsed,
                                           "judged_by_person": None})
        return self.dir


def test_percentile_and_latency_stats():
    assert M.percentile([], 90) is None
    assert M.percentile([7.0], 90) == 7.0
    assert M.percentile([1, 2, 3, 4, 5], 50) == 3
    assert M.percentile([10, 20, 30, 40], 90) == pytest.approx(37.0)       # 30 + 0.7 * (40 - 30)
    calls = [{"answered": True, "latency_s": x} for x in (10, 20, 30, 40)] + [{"answered": False, "latency_s": None}]
    s = M.latency_stats(calls)
    assert (s["n"], s["mean"], s["median"], s["p90"], s["min"], s["max"], s["sum"]) == (4, 25.0, 25.0, 37.0, 10, 40, 100)


def test_claude_done_run_tokens_cost_time(tmp_path):
    r = Run(tmp_path, CLAUDE)
    r.decision(1, claude_usage(4, 0, 20000, 1000, thinking=600), 10.0, calls=(("locate", False), ("move_palm", True)))
    r.decision(2, claude_usage(4, 20000, 5000, 500, thinking=100), 20.0)
    r.decision(3, claude_usage(2, 25000, 1000, 100, write_1h=1000), 30.0, calls=(("done", False),), tool_s=0.0)
    d = r.end("model_done", "episode ends: done declared", 3, claim="the corn is in the bowl; I measured it")
    m = M.compute(d, PRICES)
    e, t, c = m["efficiency"], m["tokens"], m["cost"]
    assert m["end"]["outcome"] == "model_done" and m["end"]["self_reported_done"] is True
    assert m["end"]["self_report"] == "success" and m["end"]["limit_reached"] is None
    assert m["end"]["limits"] == {"max_decisions": 60, "max_minutes": 30}          # this run's own budget, from provenance
    assert m["end"]["done_claim"].startswith("the corn is in the bowl") and m["end"]["give_up_reason"] is None
    assert m["end"]["counts_for_rates"] is True and m["end"]["budget_exhausted"] is None
    assert (e["llm_calls"], e["llm_calls_answered"], e["llm_calls_unanswered"]) == (3, 3, 0)
    assert (e["decisions"], e["decisions_valid"], e["decisions_invalid"], e["decisions_errored"]) == (3, 3, 0, 0)
    assert (e["tool_calls"], e["tool_calls_executed"], e["actions_moving"]) == (4, 4, 2)
    assert e["latency_s"] == {"n": 3, "mean": 20.0, "median": 20.0, "p90": 28.0, "min": 10.0, "max": 30.0, "sum": 60.0}
    # tokens: the four billed classes are disjoint; thinking is part of output
    assert (t["input_uncached"], t["cache_read"], t["cache_write"], t["output"], t["reasoning"]) == (10, 45000, 26000, 1600, 700)
    assert t["input_total"] == 71010 and t["cache_write_by_ttl"] == {"5m": 25000, "1h": 1000}
    assert t["cache_read_share"] == round(45000 / 71010, 4)
    # cost by hand, USD per 1M tokens: 10*4 + 45000*0.4 + 25000*5 + 1000*8 + 1600*20
    assert c["usd"] == pytest.approx((10 * 4 + 45000 * 0.4 + 25000 * 5 + 1000 * 8 + 1600 * 20) / 1e6)
    assert c["status"] == "ok" and c["price_id"] == "t/claude" and c["usd_per_decision"] == pytest.approx(c["usd"] / 3, abs=1e-6)
    assert sum(x["cost_usd"] for x in m["calls"]) == pytest.approx(c["usd"], abs=1e-5)
    # time: 3 observations of 2 s, 60 s of model, tools 3+3+3+0 s, wall = their sum
    tb = e["time_breakdown_s"]
    assert e["wall_time_s"] == 75.0 and tb["model"] == 60.0 and tb["observe"] == 6.0 and tb["tools"] == 9.0
    assert tb["tools_moving"] == 6.0 and tb["tools_non_moving"] == 3.0 and tb["robot_motion"] == 4.0 and tb["other"] == 0.0
    assert e["seconds_per_decision"] == 25.0 and m["warnings"] == []
    assert [x["decision"] for x in m["calls"]] == [1, 2, 3]


def test_openai_input_includes_cache_and_long_context(tmp_path):
    r = Run(tmp_path, ASTRA)
    r.decision(1, astra_usage(22068, 16764, 5178, 303, reasoning=224), 7.0)      # input includes both cache reads and writes
    r.decision(2, astra_usage(300000, 250000, 40000, 1000), 9.0)                 # above 272K: long-context prices
    d = r.end("gave_up", "episode ends: gave up", 2, claim="cannot reach the cup")
    m = M.compute(d, PRICES)
    t, c = m["tokens"], m["cost"]
    assert (t["input_uncached"], t["cache_read"], t["cache_write"], t["output"]) == (126 + 10000, 266764, 45178, 1303)
    assert t["input_total"] == 322068 and t["reasoning"] == 224 and t["cache_write_by_ttl"] == {"default": 45178}
    short = (126 * 10 + 16764 * 1 + 5178 * 12.5 + 303 * 50) / 1e6
    long = (10000 * 20 + 250000 * 2 + 40000 * 25 + 1000 * 75) / 1e6
    assert c["usd"] == pytest.approx(short + long) and c["status"] == "ok"
    assert m["calls"][0]["cost_usd"] == pytest.approx(short, abs=1e-6) and m["calls"][1]["cost_usd"] == pytest.approx(long, abs=1e-6)
    assert m["end"]["gave_up"] is True and m["end"]["self_reported_done"] is False and m["end"]["self_report"] == "failure"
    assert m["end"]["give_up_reason"] == "cannot reach the cup" and m["end"]["done_claim"] is None


def test_retried_requests_are_llm_calls_not_decisions(tmp_path):
    r = Run(tmp_path, CLAUDE)
    r.observe(1)
    r.failed_request(1, 1, s=5.0, wait=2.0)
    r.failed_request(1, 2, s=6.0, wait=4.0)
    r.decision(1, claude_usage(4, 0, 1000, 100), 10.0, attempts=3, observe=False)
    r.decision(2, claude_usage(4, 1000, 100, 100), 12.0)
    r.observe(3)
    r.failed_request(3, 1, s=3.0, traced=False, retry_row=False)      # in flight when the operator stopped the run
    d = r.end("operator_stop", "stopped by the operator (Ctrl-C)", 2)
    m = M.compute(d, PRICES)
    e = m["efficiency"]
    assert (e["llm_calls"], e["llm_calls_answered"], e["llm_calls_unanswered"]) == (5, 2, 3)
    assert (e["unanswered_retried"], e["unanswered_continuation_error"], e["unanswered_other"]) == (2, 0, 1)
    assert e["decisions"] == 2 and e["latency_s"]["n"] == 2 and e["latency_s"]["mean"] == 11.0   # failed attempts not in latency
    tb = e["time_breakdown_s"]
    assert tb["model"] == 22.0 and tb["model_failed_attempts"] == 11.0 and tb["retry_wait"] == 6.0
    assert tb["other"] == 3.0                                         # the untraced request: wall time, not model time
    assert [c["decision"] for c in m["calls"]] == [1, 1, 1, 2, None]
    assert [c["cost_usd"] is None for c in m["calls"]] == [True, True, False, False, True]
    assert m["cost"]["usd"] == pytest.approx((8 * 4 + 1000 * 0.4 + 1100 * 5 + 200 * 20) / 1e6)
    assert m["end"]["self_reported_done"] is False and m["end"]["counts_for_rates"] is False   # not_applicable


def test_invalid_decisions_count_and_behaviour_failure(tmp_path):
    r = Run(tmp_path, ASTRA)
    r.decision(1, astra_usage(1000, 0, 0, 10), 5.0)
    for k in (2, 3, 4):
        r.decision(k, astra_usage(1000, 900, 0, 10), 5.0, calls=(("move_palm", True), ("move_both", True)),
                   invalid="2 calls that move the robot (move_palm, move_both); at most one per decision")
    d = r.end("behaviour_failure", "3 invalid replies in a row: 2 calls that move the robot", 4)
    e = M.compute(d, PRICES)["efficiency"]
    assert (e["decisions"], e["decisions_valid"], e["decisions_invalid"]) == (4, 1, 3)
    assert (e["tool_calls"], e["tool_calls_executed"], e["actions_moving"]) == (7, 1, 1)   # nothing of an invalid decision runs
    m = M.compute(d, PRICES)
    assert m["end"]["outcome"] == "behaviour_failure" and m["end"]["self_reported_done"] is False
    assert m["end"]["self_report"] == "not_applicable"                              # neither done, give_up nor a limit
    assert m["end"]["counts_for_rates"] is False and m["tokens"]["input_total"] == 4000   # not_applicable


def test_rotations_and_continuation_restart(tmp_path):
    r = Run(tmp_path, CLAUDE)
    for k in (1, 2, 3):
        r.decision(k, claude_usage(4, 1000, 100, 50), 5.0, segment=0)
    r.decision(4, claude_usage(4, 500, 3000, 50), 5.0, segment=1)
    r.observe(5)
    r.failed_request(5, 1, s=1.0, traced=False, retry_row=False)      # rejected: ContinuationError (no trace row, no retry)
    r.decision(5, claude_usage(4, 500, 3500, 50), 5.0, segment=2, observe=False, calls=(("done", False),))
    segs = [{"event": "segment", "index": 0, "reason": "start", "decision": 1, "log_entries": 0},
            {"event": "segment", "index": 1, "reason": "rotation", "decision": 4, "log_entries": 3},
            {"event": "segment", "index": 2, "reason": "continuation_error:thinking signature rejected", "decision": 5, "log_entries": 4}]
    d = r.end("model_done", "episode ends: done declared", 5, claim="done", restarts=1, segments=segs)
    e = M.compute(d, PRICES)["efficiency"]
    assert (e["llm_calls"], e["llm_calls_answered"], e["decisions"]) == (6, 5, 5)
    assert (e["unanswered_retried"], e["unanswered_continuation_error"], e["unanswered_other"]) == (0, 1, 0)
    assert e["segments"] == 3 and e["continuation_restarts"] == 1


def test_infra_failure_keeps_billed_tokens_and_is_not_counted(tmp_path):
    r = Run(tmp_path, CLAUDE)
    r.decision(1, claude_usage(4, 0, 1000, 100), 5.0)
    r.observe(2)
    r.response(2, claude_usage(4, 1000, 200, 300), 8.0)                # answered and billed; its tool call raised
    r.ev.append("turns.jsonl", {"decision": 2, "calls": [{"name": "close_hand", "arguments": {}}], "error": "TypeError: x"})
    d = r.end("infra_failure", "tool calls raised TypeError: x", 2)
    m = M.compute(d, PRICES)
    e = m["efficiency"]
    assert (e["decisions"], e["decisions_valid"], e["decisions_errored"], e["llm_calls_answered"]) == (2, 1, 1, 2)
    assert m["tokens"]["output"] == 400 and m["tokens"]["cache_write"] == 1200
    assert m["cost"]["usd"] == pytest.approx((8 * 4 + 1000 * 0.4 + 1200 * 5 + 400 * 20) / 1e6)
    assert m["end"]["outcome"] == "infra_failure" and m["end"]["counts_for_rates"] is False
    assert m["end"]["self_reported_done"] is False and m["end"]["self_report"] == "not_applicable" and m["warnings"] == []


@pytest.mark.parametrize("outcome,reason,report,limit,counted", [
    ("model_done", "episode ends: done declared", "success", None, True),
    ("gave_up", "episode ends: gave up", "failure", None, True),
    ("over_budget", "60 decisions used", "none_at_limit", "decisions", True),
    ("over_budget", "30.0 minutes used", "none_at_limit", "minutes", True),
    ("safety_stop", "safety gate latched", "not_applicable", None, False),
    ("operator_stop", "stopped by the operator (Ctrl-C)", "not_applicable", None, False),
    ("operator_stop", "stopped after 2 decisions (preflight)", "not_applicable", None, False),
    ("infra_failure", "request failed 6 times", "not_applicable", None, False),
])
def test_endings_and_the_three_self_reports(tmp_path, outcome, reason, report, limit, counted):
    r = Run(tmp_path, CLAUDE)
    r.decision(1, claude_usage(4, 0, 1000, 100), 5.0)
    end = M.compute(r.end(outcome, reason, 1, claim="text" if report in ("success", "failure") else None), PRICES)["end"]
    assert end["outcome"] == outcome and end["self_report"] == report and end["limit_reached"] == limit
    assert end["counts_for_rates"] is counted and end["budget_exhausted"] == limit
    assert end["self_reported_done"] is (report == "success") and end["gave_up"] is (report == "failure")
    assert end["done_claim"] == ("text" if report == "success" else None)
    assert end["give_up_reason"] == ("text" if report == "failure" else None)


def test_judge_can_set_what_the_self_report_counts_as(tmp_path):
    """An explicit override can count an interrupted run as none_at_limit while preserving its outcome."""
    r = Run(tmp_path, CLAUDE)
    r.decision(1, claude_usage(4, 0, 1000, 100), 5.0)
    d = r.end("operator_stop", "stopped by the operator (SIGTERM)", 1)
    (d / "label.json").write_text(json.dumps({"self_report_override": "none_at_limit",
                                                     "self_report_override_reason": "stopped at 87.9 of 90 min"}))
    end = M.compute(d, PRICES)["end"]
    assert end["outcome"] == "operator_stop" and end["self_report"] == "none_at_limit"
    assert end["self_report_computed"] == "not_applicable" and end["self_report_overridden_by_judge"] is True
    assert end["self_report_override_reason"] == "stopped at 87.9 of 90 min"
    (d / "label.json").write_text(json.dumps({"self_report_override": "timeout"}))
    m = M.compute(d, PRICES)
    assert m["end"]["self_report"] == "not_applicable" and any("self_report_override" in w for w in m["warnings"])
    assert m["end"]["counts_for_rates"] is False                       # not_applicable: not counted by default
    (d / "label.json").write_text(json.dumps({"valid": True}))
    assert M.compute(d, PRICES)["end"]["counts_for_rates"] is True     # unless the judge marks it valid


def test_judge_task_text_regroups_a_run(tmp_path):
    """Group by the corrected task text and preserve the original prompt in provenance."""
    r = Run(tmp_path, CLAUDE)
    r.decision(1, claude_usage(4, 0, 1000, 100), 5.0)
    d = r.end("model_done", "episode ends: done declared", 1, claim="c")
    (d / "label.json").write_text(json.dumps({"task_text": "Put all the balls into the bin."}))
    run = M.compute(d, PRICES)["run"]
    assert run["task"] == "Put all the balls into the bin." and run["task_as_run"] != run["task"]


def test_limits_come_from_the_run_not_from_a_constant(tmp_path):
    r = Run(tmp_path, CLAUDE)
    prov = json.loads((r.dir / "provenance.json").read_text())
    prov["config"]["harness"]["budget"] = {"max_decisions": 90, "max_minutes": 60}
    (r.dir / "provenance.json").write_text(json.dumps(prov))
    r.decision(1, claude_usage(4, 0, 1000, 100), 5.0)
    m = M.compute(r.end("over_budget", "90 decisions used", 1), PRICES)
    assert m["end"]["limits"] == {"max_decisions": 90, "max_minutes": 60} and m["run"]["budget"] == m["end"]["limits"]
    assert m["end"]["self_report"] == "none_at_limit" and m["end"]["limit_reached"] == "decisions"


def test_a_preflight_run_has_no_self_report(tmp_path):
    r = Run(tmp_path, CLAUDE, mode="preflight")
    r.decision(1, claude_usage(4, 0, 1000, 100), 5.0, calls=(("done", False),))
    end = M.compute(r.end("model_done", "episode ends: done declared", 1, claim="c"), PRICES)["end"]
    assert end["self_report"] == "not_applicable" and end["outcome"] == "model_done" and end["counts_for_rates"] is False


def test_incomplete_run_without_result(tmp_path):
    r = Run(tmp_path, CLAUDE)
    r.decision(1, claude_usage(4, 0, 1000, 100), 5.0)
    r.observe(2)                                                       # killed here: no result.json, no context.jsonl
    m = M.compute(r.dir, PRICES)
    assert m["end"]["outcome"] == "incomplete" and m["end"]["result_present"] is False
    assert m["end"]["counts_for_rates"] is False and m["end"]["self_reported_done"] is False
    assert m["end"]["self_report"] == "not_applicable"
    assert m["efficiency"]["decisions"] == 1 and m["efficiency"]["segments"] == 1
    assert m["efficiency"]["wall_time_s"] == 12.0                       # last trace timestamp - provenance.started
    assert any("no result.json" in w for w in m["warnings"]) and m["cost"]["usd"] is not None


def test_run_stopped_before_any_decision_is_not_counted(tmp_path):
    r = Run(tmp_path, CLAUDE)
    r.observe(1)
    m = M.compute(r.end("operator_stop", "stopped by the operator (Ctrl-C)", 0), PRICES)
    assert m["efficiency"]["decisions"] == 0 and m["efficiency"]["llm_calls"] == 0 and m["end"]["counts_for_rates"] is False
    assert m["cost"]["usd"] == 0.0 and m["efficiency"]["seconds_per_decision"] is None and m["warnings"] == []


def test_resumed_run_reports_its_own_part(tmp_path):
    r = Run(tmp_path, ASTRA, resumed={"from_outcome": "infra_failure", "from_run": "20261116T000000-first", "first_decision": 24, "elapsed_s_carried": 500.0})
    r.decision(24, astra_usage(1000, 0, 0, 10), 5.0)
    r.decision(25, astra_usage(1000, 0, 0, 10), 5.0, calls=(("done", False),))
    d = r.end("model_done", "episode ends: done declared", 25, claim="ok", elapsed=520.0)
    m = M.compute(d, PRICES)
    assert m["run"]["resumed_from"] == "20261116T000000-first" and m["run"]["decisions_carried"] == 23
    assert m["efficiency"]["decisions"] == 2 and m["efficiency"]["wall_time_s"] == 20.0 and m["warnings"] == []


def test_cost_is_the_vendor_list_price_with_the_platform_rate_beside_it(tmp_path):
    """cost = the vendor's list price whatever platform served the run; the platform's own rate is
    information only, and the basis is said in metrics.json."""
    r = Run(tmp_path, CLAUDE)                                           # Bedrock us-east-1
    r.decision(1, claude_usage(100, 2000, 1000, 500), 5.0)
    c = M.compute(r.end("gave_up", "x", 1), PRICES)["cost"]
    assert c["price_basis"] == "vendor_list" and c["price_id"] == "t/claude" and c["status"] == "ok"
    assert "list price" in c["price_basis_note"]
    assert c["usd"] == pytest.approx((100 * 4 + 2000 * 0.4 + 1000 * 5 + 500 * 20) / 1e6)
    assert c["platform_price_id"] == "t/claude@bedrock" and c["usd_platform_rate"] == pytest.approx(c["usd"] * 1.1, abs=1e-6)
    # another region: the list price still applies; the platform row was checked for us-east-1 only, so no platform rate
    r = Run(tmp_path, {**CLAUDE, "region": "eu-west-1"}, name="eu")
    r.decision(1, claude_usage(100, 2000, 1000, 500), 5.0)
    c2 = M.compute(r.end("gave_up", "x", 1), PRICES)["cost"]
    assert c2["usd"] == c["usd"] and c2["status"] == "ok" and c2["usd_platform_rate"] is None
    # a table that says `platform` prices the run at the platform's rate
    c3 = M.compute(r.dir.parent / "20261116T000000-synthetic", {**PRICES, "default_basis": "platform"})["cost"]
    assert c3["price_basis"] == "platform" and c3["price_id"] == "t/claude@bedrock" and c3["usd"] == pytest.approx(c["usd"] * 1.1, abs=1e-6)


def test_cost_statuses(tmp_path):
    def run(provider, name):
        r = Run(tmp_path, provider, name=name)
        r.decision(1, claude_usage(4, 0, 1000, 100) if r.claude else astra_usage(1000, 0, 0, 10), 5.0)
        return M.compute(r.end("gave_up", "x", 1), PRICES)["cost"]

    c = run({**CLAUDE, "model": "anthropic.claude-fable-5-2"}, "a")
    assert c["status"] == "unverified_price" and c["usd"] is not None and c["price_verified"] is False
    assert any("unverified" in n for n in c["notes"])
    c = run({**CLAUDE, "model": "test-unpriced-model"}, "b")            # not in the table: no number, said so
    assert c["status"] == "no_price" and c["usd"] is None and "price entry" in c["notes"][0]
    c = run({**CLAUDE, "model": "test-platform-only"}, "c")             # only a platform row: no list price, no guess
    assert c["status"] == "no_price" and c["usd"] is None and c["usd_platform_rate"] is not None
    c = run({**ASTRA, "path": "custom_endpoint"}, "d")                                     # custom endpoints have their own prices
    assert c["status"] == "no_price" and c["platform"] == "openai-custom"
    c = run({"provider": "scripted", "path": "none", "model": "scripted"}, "e")
    assert c["status"] == "not_applicable" and c["usd"] is None
    # a service tier other than the priced one is flagged
    r = Run(tmp_path, CLAUDE, name="f")
    r.decision(1, {**claude_usage(4, 0, 1000, 100), "service_tier": "priority"}, 5.0)
    c = M.compute(r.end("gave_up", "x", 1), PRICES)["cost"]
    assert c["status"] == "unverified_price" and any("priority" in n for n in c["notes"])


def test_tokens_fall_back_to_turns_when_a_response_file_is_missing(tmp_path):
    r = Run(tmp_path, ASTRA)
    r.decision(1, astra_usage(1000, 600, 300, 10), 5.0)
    (r.dir / "model/0001_response.json").rename(r.dir / "model/0001_response.json.moved")
    r.ev.model("response", {"latency_s": 5.0})                         # a response record without a body
    m = M.compute(r.end("gave_up", "x", 1), PRICES)
    assert m["calls"][0]["tokens_source"] == "turns.jsonl"
    assert (m["tokens"]["input_uncached"], m["tokens"]["cache_read"], m["tokens"]["cache_write"]) == (100, 600, 300)


def test_label_slot_and_per_step_rate(tmp_path):
    r = Run(tmp_path, CLAUDE)
    r.decision(1, claude_usage(4, 0, 1000, 100), 5.0, calls=(("done", False),))
    d = r.end("model_done", "episode ends: done declared", 1, claim="done")
    m = M.write_metrics(d, _prices_file(tmp_path))
    label = json.loads((d / "label.json").read_text())
    assert label["success"] is None and label["steps"] == [] and label["schema"] == M.LABEL_SCHEMA
    assert m["judgment"]["per_step_success_rate"] is None
    assert json.loads((d / "metrics.json").read_text())["schema"] == M.SCHEMA
    # the judge fills it in; recomputing keeps the label and derives the rest
    label.update(task_id="T03", category="manipulation", success=False, judged_by="judge",
                 steps=[{"name": "grasp", "success": True}, {"name": "lift", "success": True}, {"name": "place", "success": False}])
    (d / "label.json").write_text(json.dumps(label))
    m = M.write_metrics(d, _prices_file(tmp_path))
    assert json.loads((d / "label.json").read_text())["task_id"] == "T03"      # never overwritten
    o = m["judgment"]
    assert (o["steps_succeeded"], o["steps_total"], o["per_step_success_rate"]) == (2, 3, 0.6667)
    # the human judgment and the model's own report sit side by side; nothing is derived from the pair
    assert o["success"] is False and m["end"]["self_report"] == "success"
    assert not {"done_but_failed", "success_without_done"} & set(o)
    # counts instead of a step list; a run the judge invalidates leaves the rates
    label.update(steps=[], steps_succeeded=3, steps_total=4, success=True, valid=False, invalid_reason="object fell before the start")
    (d / "label.json").write_text(json.dumps(label))
    m = M.compute(d, PRICES)
    assert m["judgment"]["per_step_success_rate"] == 0.75 and m["judgment"]["success"] is True
    assert m["end"]["counts_for_rates"] is False


def _prices_file(tmp_path: Path) -> Path:
    p = tmp_path / "prices.test.json"
    p.write_text(json.dumps(PRICES))
    return p


def _labelled(tmp_path, name, provider, outcome, success, *, lat=10.0, steps=None, task="T01", category="manipulation",
              task_text="put the corn in the bowl", **run):
    r = Run(tmp_path, provider, name=name, task=task_text, **run)
    use = claude_usage(4, 0, 1000, 100) if r.claude else astra_usage(1000, 0, 0, 10)
    r.decision(1, use, lat, calls=(("done", False),) if outcome == "model_done" else (("move_palm", True),))
    d = r.end(outcome, "60 decisions used" if outcome == "over_budget" else "r", 1,
              claim="c" if outcome in ("model_done", "gave_up") else None)
    lab = dict(M.LABEL_TEMPLATE, task_id=task, category=category, success=success)
    if steps:
        lab.update(steps_succeeded=steps[0], steps_total=steps[1])
    (d / "label.json").write_text(json.dumps(lab))
    return d


def test_table_and_summary(tmp_path):
    runs = tmp_path / "runs"
    _labelled(runs, "r1", CLAUDE, "model_done", True, lat=10.0, steps=(4, 4))
    _labelled(runs, "r2", CLAUDE, "model_done", False, lat=20.0, steps=(2, 4))      # declared done, judged failed
    _labelled(runs, "r3", CLAUDE, "gave_up", False, lat=30.0, steps=(1, 4))
    _labelled(runs, "r4", CLAUDE, "infra_failure", None, lat=99.0)                   # not counted
    _labelled(runs, "r5", CLAUDE, "model_done", None, lat=40.0)                      # counted, not labelled yet
    _labelled(runs, "r6", ASTRA, "over_budget", False, lat=5.0)
    (runs / "_aborted").mkdir()
    out_csv, out_md = tmp_path / "t.csv", tmp_path / "t.md"
    assert M.main(["--prices", str(_prices_file(tmp_path)), "--no-write", "--csv", str(out_csv), "--md", str(out_md), str(runs)]) == 0
    assert not (runs / "r1/metrics.json").exists()                                   # --no-write leaves the runs alone
    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert [x["run_id"] for x in rows] == ["r1", "r2", "r3", "r4", "r5", "r6"] and tuple(rows[0]) == M.COLUMNS
    assert rows[1]["judged_success"] == "False" and rows[1]["self_report"] == "success"      # recorded side by side
    assert [x["self_report"] for x in rows] == ["success", "success", "failure", "not_applicable", "success", "none_at_limit"]
    assert rows[5]["limit_reached"] == "decisions" and rows[2]["self_report_text"] == "c" and rows[3]["self_report_text"] == ""
    assert rows[1]["judged_per_step_success"] == "0.5" and rows[0]["task_id"] == "T01" and rows[3]["counts_for_rates"] == "False"
    assert float(rows[0]["cost_usd"]) == pytest.approx((4 * 4 + 1000 * 5 + 100 * 20) / 1e6) and rows[0]["cost_status"] == "ok"
    ms = [M.compute(d, PRICES) for d in M.run_dirs([runs])]
    s = {x["model"]: x for x in M.summarise(ms)}
    c = s["anthropic.claude-opus-5-5"]
    assert (c["runs"], c["runs_counted"], c["runs_labelled"]) == (5, 4, 3)
    assert c["success_rate"] == round(1 / 3, 4) and c["per_step_success_mean"] == round((1 + 0.5 + 0.25) / 3, 4)
    assert c["runs_self_report"] == 4 and c["self_report_success_rate"] == 0.75 and c["self_report_failure_rate"] == 0.25
    assert c["none_at_limit_rate"] == 0.0
    assert c["latency_mean_s_median"] == 25.0 and c["decisions_median"] == 1          # r4 (99 s) is not counted
    a = s["gpt-6.2-astra"]
    assert a["none_at_limit_rate"] == 1.0 and a["self_report_success_rate"] == 0.0 and a["success_rate"] == 0.0
    assert (a["none_at_limit_decisions"], a["none_at_limit_minutes"]) == (1, 0)
    md = out_md.read_text(encoding="utf-8")
    assert "Done rate" in md and "| T01 |" in md and "infra_failure (excluded)" in md and "none_at_limit (decisions)" in md


def test_self_report_rates_leave_out_technical_endings(tmp_path):
    runs = tmp_path / "runs"
    _labelled(runs, "a", CLAUDE, "model_done", True)
    _labelled(runs, "b", CLAUDE, "gave_up", False)
    _labelled(runs, "c", CLAUDE, "over_budget", False)
    _labelled(runs, "d", CLAUDE, "safety_stop", False)          # counted (the judge judged it), but no self-report
    _labelled(runs, "e", CLAUDE, "infra_failure", None)         # not counted at all
    s = M.group_stats([M.compute(d, PRICES) for d in M.run_dirs([runs])])
    assert (s["runs"], s["runs_counted"], s["runs_labelled"], s["runs_self_report"]) == (5, 3, 3, 3)   # not_applicable not counted
    assert (s["self_report_success_rate"], s["self_report_failure_rate"], s["none_at_limit_rate"]) == (0.3333, 0.3333, 0.3333)
    assert s["success_rate"] == 0.3333                            # the safety stop (not_applicable) is not counted
    assert M.group_stats([])["self_report_success_rate"] is None


def test_agreement_statistics_are_gone():
    """record only; no statistics over judge success x self-report for now."""
    assert not any(hasattr(M, n) for n in ("confusion", "agreement", "write_agreement_csv"))
    assert not [c for c in M.COLUMNS + M.PIVOT_CSV_STATS if any(w in c for w in ("kappa", "agreement", "false_done", "missed", "done_but"))]
    with pytest.raises(SystemExit):
        M.main(["--agreement-csv", "a.csv", "."])


def _results_runs(runs):
    """Two tasks x two models, labelled by the judge: T01 with Claude has a false done and an uncounted run; T02 with
    Claude succeeded without the model saying so."""
    t1 = dict(task="T01", category="manipulation", task_text="put the corn in the bowl")
    t2 = dict(task="T02", category="tool-use", task_text="pick the cotton with the tongs")
    for name, provider, outcome, success, k in (
            ("r1", CLAUDE, "model_done", True, t1), ("r2", CLAUDE, "model_done", False, t1), ("r3", CLAUDE, "gave_up", False, t1),
            ("r4", CLAUDE, "infra_failure", None, t1), ("r6", ASTRA, "over_budget", False, t1),
            ("r7", CLAUDE, "gave_up", True, t2), ("r8", ASTRA, "model_done", True, t2)):
        _labelled(runs, name, provider, outcome, success, task=k["task"], category=k["category"], task_text=k["task_text"])
    return [M.compute(d, PRICES) for d in M.run_dirs([runs])]


CL, AS = "anthropic.claude-opus-5-5 / high", "gpt-6.2-astra / high"


def test_results_table_task_by_model(tmp_path):
    ms = _results_runs(tmp_path / "runs")
    pv = M.pivot(ms)
    assert pv["columns"] == [CL, AS]
    assert [(r["category"], r["task_id"], r["task"]) for r in pv["rows"]] == [
        ("manipulation", "T01", "put the corn in the bowl"), ("tool-use", "T02", "pick the cotton with the tongs")]
    c = pv["rows"][0]["cells"][CL]
    assert (c["runs"], c["runs_counted"], c["runs_labelled"]) == (4, 3, 3)
    assert c["success_rate"] == 0.3333 and c["runs_self_report"] == 3
    assert (c["self_report_success_rate"], c["self_report_failure_rate"], c["none_at_limit_rate"]) == (0.6667, 0.3333, 0.0)
    assert c["wall_time_s_mean"] == 15.0 and c["llm_calls_mean"] == 1.0 and c["decisions_mean"] == 1.0
    assert c["latency_mean_s_median"] == 10.0 and c["input_tokens_mean"] == 1004 and c["output_tokens_mean"] == 100
    one = (4 * 4 + 1000 * 5 + 100 * 20) / 1e6               # one Claude run at the list price
    assert c["cost_usd_mean"] == round(one, 4) and c["cost_usd_total"] == round(3 * one, 4)
    # the two cost-per-success figures are different numbers with different denominators
    assert c["cost_per_judged_success"] == round(3 * one / 1, 4) and c["cost_per_self_reported_done"] == round(3 * one / 2, 4)
    a = pv["rows"][0]["cells"][AS]                          # over budget, judged failed: no success, no done
    assert a["success_rate"] == 0.0 and a["cost_per_judged_success"] is None and a["cost_per_self_reported_done"] is None
    assert a["none_at_limit_rate"] == 1.0 and a["none_at_limit_decisions"] == 1 and a["self_report_success_rate"] == 0.0
    m = pv["rows"][1]["cells"][CL]                          # T02 with Claude: gave up, judge says it succeeded
    assert m["self_report_failure_rate"] == 1.0 and m["success_rate"] == 1.0 and m["cost_per_self_reported_done"] is None
    assert m["cost_per_judged_success"] == round(one, 4)
    tot = pv["all_tasks"][CL]
    assert (tot["runs"], tot["runs_labelled"], tot["success_rate"], tot["self_report_success_rate"]) == (5, 4, 0.5, 0.5)

    out = tmp_path / "out"
    out.mkdir()
    assert M.main(["--prices", str(_prices_file(tmp_path)), "--no-write", "--md", str(out / "t.md"), "--pivot-csv", str(out / "p.csv"),
                   "--csv", str(out / "runs.csv"), str(tmp_path / "runs")]) == 0
    md = (out / "t.md").read_text(encoding="utf-8")
    assert "## Results by task and model" in md and f"| Category | Task ID | Task | {CL} | {AS} |" in md
    assert "| manipulation | T01 | put the corn in the bowl | Runs 4 (3 counted, 3 judged)<br>Success rate 0.333<br>" in md
    assert "Done rate 0.667<br>Give-up rate 0.333<br>Limit reached 0<br>" in md
    assert "Cost per judged success (USD)" in md and "Cost per done claim (USD)" in md and "## Individual runs" in md
    assert not any(w in md for w in ("Cohen", "agreement rate", "false positives", "false negatives"))
    p = list(csv.reader((out / "p.csv").open(encoding="utf-8")))
    assert p[0][:3] == ["category", "task_id", "task"] and f"{CL} | success_rate" in p[0] and f"{AS} | cost_per_judged_success" in p[0]
    assert len(p) == 4 and p[1][:3] == ["manipulation", "T01", "put the corn in the bowl"] and p[3][2] == "(all tasks)"
    assert p[1][p[0].index(f"{CL} | success_rate")] == "0.3333" and p[1][p[0].index(f"{CL} | cost_per_self_reported_done")] == str(round(3 * one / 2, 4))
    assert p[1][p[0].index(f"{CL} | self_report_success_rate")] == "0.6667" and p[1][p[0].index(f"{AS} | none_at_limit_rate")] == "1.0"
    assert not any((tmp_path / "runs" / r / "metrics.json").exists() for r in ("r1", "r8"))


def test_columns_split_by_harness_config_only_where_needed(tmp_path):
    runs = tmp_path / "runs"
    _labelled(runs, "a", CLAUDE, "model_done", True)
    _labelled(runs, "b", CLAUDE, "model_done", True, harness_file="harness.v2-fingers.json")
    _labelled(runs, "c", ASTRA, "model_done", True)
    pv = M.pivot([M.compute(d, PRICES) for d in M.run_dirs([runs])])
    assert pv["columns"] == [CL + " @ harness.v2-fingers.json", CL + " @ harness.v2.json", AS]
    assert all(pv["rows"][0]["cells"][c]["runs"] == 1 for c in pv["columns"])


def test_task_id_category_repeat_from_provenance_and_label_override(tmp_path):
    r = Run(tmp_path, CLAUDE, task_id="T07", category="tool-use", repeat=3)
    r.decision(1, claude_usage(4, 0, 1000, 100), 5.0)
    d = r.end("gave_up", "x", 1)
    m = M.compute(d, PRICES)
    assert (m["run"]["task_id"], m["run"]["category"], m["run"]["repeat"]) == ("T07", "tool-use", 3)
    x = M.row(m)
    assert (x["task_id"], x["category"], x["repeat"], x["price_basis"]) == ("T07", "tool-use", 3, "vendor_list")
    (d / "label.json").write_text(json.dumps(dict(M.LABEL_TEMPLATE, task_id="T07b")))
    m = M.compute(d, PRICES)
    assert (m["run"]["task_id"], m["run"]["category"]) == ("T07b", "tool-use")      # the judge's label wins where it is filled


def test_merge_resumed_sums_the_episode(tmp_path):
    a = Run(tmp_path, ASTRA, name="first")
    a.decision(1, astra_usage(1000, 0, 0, 10), 10.0)
    a.observe(2)
    for k in (1, 2):
        a.failed_request(2, k, s=2.0, wait=1.0)
    da = a.end("infra_failure", "request failed 2 times", 1)
    b = Run(tmp_path, ASTRA, name="second", resumed={"from_outcome": "infra_failure", "from_run": "first", "first_decision": 2, "elapsed_s_carried": 20.0})
    b.decision(2, astra_usage(2000, 1000, 0, 20), 30.0, calls=(("done", False),), tool_s=0.0)
    db = b.end("model_done", "episode ends: done declared", 2, claim="ok", elapsed=52.0)
    ms = [M.compute(da, PRICES), M.compute(db, PRICES)]
    merged = M.merge_resumed(ms)
    assert len(merged) == 1
    m = merged[0]
    e = m["efficiency"]
    assert m["run"]["chain"] == ["first", "second"] and m["end"]["outcome"] == "model_done" and m["end"]["counts_for_rates"] is True
    assert (e["decisions"], e["llm_calls"], e["llm_calls_unanswered"]) == (2, 4, 2)
    assert e["wall_time_s"] == ms[0]["efficiency"]["wall_time_s"] + 32.0 and e["latency_s"]["mean"] == 20.0
    assert m["tokens"]["input_total"] == 3000 and m["cost"]["usd"] == pytest.approx(ms[0]["cost"]["usd"] + ms[1]["cost"]["usd"])
    assert M.merge_resumed([ms[1]])[0]["run"].get("chain") is None                    # predecessor not given: left as is


def test_cli_writes_and_print_does_not(tmp_path, capsys):
    r = Run(tmp_path, CLAUDE)
    r.decision(1, claude_usage(4, 0, 1000, 100), 5.0)
    d = r.end("gave_up", "episode ends: gave up", 1, claim="no")
    prices = _prices_file(tmp_path)
    assert M.main(["--prices", str(prices), "--print", str(d)]) == 0
    assert not (d / "metrics.json").exists() and not (d / "label.json").exists()
    assert json.loads(capsys.readouterr().out)["end"]["outcome"] == "gave_up"
    assert M.main(["--prices", str(prices), str(d)]) == 0
    first = json.loads((d / "metrics.json").read_text())
    assert M.main(["--prices", str(prices), str(d)]) == 0                            # re-runnable: same numbers
    second = json.loads((d / "metrics.json").read_text())
    first.pop("computed_at"), second.pop("computed_at")
    assert first == second and first["cost"]["prices_file_sha256"]


def test_shipped_price_table():
    """configs/prices.json: every entry priced completely, dated and sourced; all presets resolve."""
    p = M.load_prices()
    for e in p["entries"]:
        assert e["date_checked"] and isinstance(e["verified"], bool) and (e["sources"] or not e["verified"]), e["id"]
        tiers = [e] + ([e["long_context"]] if "long_context" in e else [])
        for t in tiers:
            assert all(t[k] > 0 for k in ("input", "output", "cache_read")) and t["cache_read"] < t["input"] < t["output"]
            assert e["cache_write_default_ttl"] in t["cache_write"]
            # a cache write costs more than plain input, or nothing at all (Gemini's implicit caching)
            assert all(v > t["input"] for v in t["cache_write"].values()) or t["cache_write"] == {"implicit": 0.0}
    matched = set()
    for cfg in (M.DEFAULT_PRICES.parent / "models").glob("*.json"):
        model = json.loads(cfg.read_text())
        entry, note = M.find_price(p, M.platform_of(model), model["model"], model.get("region"))
        assert entry is not None and note == "", cfg
        matched.add(entry["id"])
    assert len(matched) == len(p["entries"]) == 7


def test_gemini_usage_metadata_is_read_from_the_response_file():
    body = {"modelVersion": "gemini-4-carbon", "candidates": [{"finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1000, "cachedContentTokenCount": 600, "candidatesTokenCount": 50,
                              "thoughtsTokenCount": 400, "trafficType": "ON_DEMAND"}}
    tk = M.tokens_from_response(body, "gemini_vertex")
    assert (tk["input_total"], tk["input_uncached"], tk["cache_read"], tk["cache_write"]) == (1000, 400, 600, 0)
    assert (tk["output"], tk["reasoning"]) == (450, 400)


# Pricing coverage
def test_merge_resumed_adds_each_segment_once_in_a_chain_of_three(tmp_path):
    """Three segments were 6 decisions / 60 s: the merged second segment was added to the third again."""
    a = Run(tmp_path, ASTRA, name="s1")
    a.decision(1, astra_usage(1000, 0, 0, 10), 10.0)
    da = a.end("infra_failure", "request failed", 1, elapsed=20.0)
    b = Run(tmp_path, ASTRA, name="s2", resumed={"from_outcome": "infra_failure", "from_run": "s1", "first_decision": 2, "elapsed_s_carried": 20.0})
    b.decision(2, astra_usage(1000, 0, 0, 10), 10.0)
    db = b.end("infra_failure", "request failed", 2, elapsed=40.0)
    c = Run(tmp_path, ASTRA, name="s3", resumed={"from_outcome": "infra_failure", "from_run": "s2", "first_decision": 3, "elapsed_s_carried": 40.0})
    c.decision(3, astra_usage(1000, 0, 0, 10), 10.0, calls=(("done", False),), tool_s=0.0)
    dc = c.end("model_done", "episode ends: done declared", 3, claim="ok", elapsed=60.0)
    ms = [M.compute(d, PRICES) for d in (da, db, dc)]
    for order in (ms, ms[::-1], [ms[1], ms[2], ms[0]]):
        (m,) = M.merge_resumed(order)
        assert m["run"]["chain"] == ["s1", "s2", "s3"] and m["end"]["outcome"] == "model_done"
        assert m["efficiency"]["decisions"] == 3 and m["efficiency"]["llm_calls"] == 3 and len(m["calls"]) == 3
        assert m["efficiency"]["wall_time_s"] == pytest.approx(sum(x["efficiency"]["wall_time_s"] for x in ms))
        assert m["tokens"]["input_total"] == 3000 and m["cost"]["usd"] == pytest.approx(sum(x["cost"]["usd"] for x in ms))


def test_per_step_rate_needs_every_step_judged():
    """Two steps true and two left null of four read as 1.0 (and overwrote the written steps_total)."""
    steps = [{"name": "a", "success": True}, {"name": "b", "success": True}, {"name": "c", "success": None}, {"name": "d", "success": None}]
    o = M.judgment_block({"steps": steps, "steps_total": 4, "steps_succeeded": 2})
    assert (o["steps_total"], o["steps_succeeded"], o["per_step_success_rate"]) == (None, None, None)
    for s in steps[2:]:
        s["success"] = False
    o = M.judgment_block({"steps": steps})
    assert (o["steps_total"], o["steps_succeeded"], o["per_step_success_rate"]) == (4, 2, 0.5)
    o = M.judgment_block({"steps": [], "steps_total": 4, "steps_succeeded": 3})       # counts without a list: as written
    assert o["per_step_success_rate"] == 0.75


def test_benchmark_models_have_verified_list_prices():
    """Resolve the benchmark models to verified list prices, including the on-demand tier."""
    p = M.load_prices()
    want = {"gpt-6.3-astra": (8.0, 40.0, 0.4), "claude-fable-5-2": (8.0, 40.0, 0.2), "claude-opus-5-5": (4.0, 20.0, 0.2), "gpt-6.2-astra": (8.0, 40.0, 0.4),
            "gpt-6.2-sol": (2.0, 10.0, 0.1), "gemini-4-carbon": (4.0, 20.0, 0.2), "gemini-4-neon": (3.0, 15.0, 0.15)}
    for model, (inp, out, read) in want.items():
        (e,) = [x for x in p["entries"] if x["basis"] == "vendor_list" and model in x["models"]]
        assert (e["input"], e["output"], e["cache_read"]) == (inp, out, read) and e["verified"] is True, model
    for model in ("gpt-6.2-astra", "gpt-6.3-astra", "gpt-6.2-sol"):          # writes 1.25x / 2.5x; long context 2x input, 1.5x output
        (e,) = [x for x in p["entries"] if model in x["models"]]
        assert e["cache_write"] == {"30m": 1.25 * e["input"], "12h": 2.5 * e["input"]}
        lc = e["long_context"]
        assert (lc["above_input_tokens"], lc["input"], lc["output"]) == (272000, 2 * e["input"], 1.5 * e["output"])
    # a Gemini reply as Vertex returns it: priced, and the tier label is the priced one
    body = {"usageMetadata": {"promptTokenCount": 100_000, "cachedContentTokenCount": 60_000, "candidatesTokenCount": 1_000,
                              "thoughtsTokenCount": 3_000, "trafficType": "ON_DEMAND"}}
    tk = M.tokens_from_response(body, "gemini_vertex")
    (neon,) = [x for x in p["entries"] if "gemini-4-neon" in x["models"]]
    usd, problem = M.price_call(tk, neon)
    assert problem == "" and sum(usd.values()) == pytest.approx(40_000 * 3 / 1e6 + 60_000 * 0.15 / 1e6 + 4_000 * 15 / 1e6)


def test_openai_cache_writes_are_priced_by_their_lifetime():
    body = {"usage": {"input_tokens": 10_000, "output_tokens": 100, "input_tokens_details": {
        "cached_tokens": 2_000, "cache_write_tokens": 6_000, "cache_write_tokens_details": {"ttl_30m_tokens": 4_000, "ttl_12h_tokens": 2_000}}}}
    tk = M.tokens_from_response(body, "openai_responses")
    assert tk["cache_write_by_ttl"] == {"30m": 4_000, "12h": 2_000} and tk["input_uncached"] == 2_000
    body["usage"]["input_tokens_details"].pop("cache_write_tokens_details")
    assert M.tokens_from_response(body, "openai_responses")["cache_write_by_ttl"] == {"default": 6_000}


def test_moving_actions_are_the_motions_that_started(tmp_path):
    r = Run(tmp_path, CLAUDE)
    r.decision(1, claude_usage(4, 0, 1000, 100), 5.0)                      # one motion that ran
    d = r.end("gave_up", "episode ends: gave up", 1, claim="no")
    with open(d / "trace.jsonl", "a") as f:                                # ... and one refused before any motion
        f.write(json.dumps({"decision": 1, "kind": "tool", "name": "move_palm", "moving": True, "t_start": 1.0, "t_end": 1.2, "ok": False}) + "\n")
        f.write(json.dumps({"decision": 2, "kind": "model", "attempt": 1, "t_start": 100.0, "t_end": 130.0, "abandoned": "time limit"}) + "\n")
    e = M.compute(d, PRICES)["efficiency"]
    assert (e["actions_moving"], e["actions_moving_refused"]) == (1, 1)
    assert e["time_breakdown_s"]["model_failed_attempts"] == 30.0          # the request abandoned at the time limit


def test_existing_label_is_preserved(tmp_path):
    run = Run(tmp_path, CLAUDE)
    d = run.end("gave_up", "gave up", 0)
    old = d / "owner_label.json"
    old.write_text('{"schema":"old","success":true,"unused":false}')
    saved = old.read_bytes()
    m = M.write_metrics(d, _prices_file(tmp_path))
    assert m["judgment"]["success"] is True
    assert not (d / "label.json").exists()
    (d / "label.json").write_text('{"success": false}')
    assert M.compute(d, PRICES)["judgment"]["success"] is False
    assert old.read_bytes() == saved
    assert m["judgment"]["schema"] == M.LABEL_SCHEMA
    assert set(m["judgment"]) == set(M.judgment_block(M.read_label(d)))


def test_custom_openai_endpoint_uses_separate_prices(monkeypatch):
    import openai
    from we_harness.providers.openai_responses import OpenAIResponses

    monkeypatch.setenv("OPENAI_API_KEY", "example")
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: object())
    endpoint = "https://example.invalid/v1"
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    default = OpenAIResponses(ASTRA["model"]).describe()
    custom = OpenAIResponses(ASTRA["model"], base_url=endpoint).describe()
    assert default["path"] == "api" and custom["path"] == "custom_endpoint"
    monkeypatch.setenv("OPENAI_BASE_URL", endpoint)
    assert OpenAIResponses(ASTRA["model"]).describe() == custom
    assert endpoint not in json.dumps(custom)
    assert M.cost_of([], PRICES, custom)["status"] == "no_price"
    price = next(e for e in PRICES["entries"] if e["id"] == "t/astra")
    table = {"entries": [dict(price, id="test-custom", platforms=["openai-custom"])]}
    calls = [{"answered": True, "tokens": M.tokens_from_response(
        {"usage": {"input_tokens": 1000, "output_tokens": 20}}, "openai_responses")}]
    priced = M.cost_of(calls, table, custom)
    assert priced["price_id"] == "test-custom" and priced["usd"] == pytest.approx(0.011)
    assert M.cost_of([], table, default)["status"] == "no_price"


def recovery(**changes):
    return {"from_run": "first", "from_outcome": "infra_failure",
            "first_decision": 2, "elapsed_s_carried": 10.0, **changes}


@pytest.mark.parametrize("changes", [
    {"elapsed_s_carried": 1800}, {"first_decision": 61}, {"elapsed_s_carried": -1},
    {"elapsed_s_carried": float("nan")}, {"first_decision": 0}, {"first_decision": 1.5},
    {"from_run": []}, {"from_outcome": None}, {"from_outcome": "model_done"}, {"from_outcome": "over_budget"}, {"scored": False},
])
def test_ineligible_recovery_is_rejected(tmp_path, changes):
    run = Run(tmp_path, ASTRA, name="later", resumed=recovery(**changes))
    with pytest.raises(M.UnscoredRun):
        M.compute(run.dir, PRICES)


@pytest.mark.parametrize("budget", [{}, {"max_minutes": "40"}, {"max_minutes": 40, "max_decisions": -1}])
def test_recovery_requires_a_valid_budget(budget):
    with pytest.raises(M.UnscoredRun):
        M._resume_progress("later", recovery(), budget)


def test_last_allowed_decision_and_unlimited_decisions():
    counters = recovery(first_decision=60, elapsed_s_carried=1799.9)
    assert M._resume_progress("later", counters, {"max_minutes": 30, "max_decisions": 60}) == (59, 1799.9)
    assert M._resume_progress("later", recovery(first_decision=250), {"max_minutes": 40, "max_decisions": None}) == (249, 10.0)


def test_recovery_cannot_change_budget_or_replace_finished_trial(tmp_path):
    first = Run(tmp_path, ASTRA, name="first")
    later = Run(tmp_path, ASTRA, name="later", resumed=recovery())
    a = M.compute(first.end("infra_failure", "interrupted", 1), PRICES)
    b = M.compute(later.end("model_done", "done", 2), PRICES)
    b["run"]["budget"]["max_minutes"] += 1
    with pytest.raises(M.UnscoredRun):
        M.merge_resumed([a, b])
    b["run"]["budget"] = a["run"]["budget"]
    a["run"]["resumed_from"] = "later"
    b["end"]["outcome"] = "infra_failure"
    with pytest.raises(M.UnscoredRun):
        M.merge_resumed([a, b])
    a["run"]["resumed_from"] = None
    a["end"]["outcome"] = "gave_up"
    with pytest.raises(M.UnscoredRun):
        M.merge_resumed([a, b])


def test_trial_at_time_limit_still_counts(tmp_path):
    run = Run(tmp_path, CLAUDE, name="first")
    run.decision(1, claude_usage(4, 0, 1000, 100), 5.0)
    first = run.end("over_budget", "30 minutes used", 1, elapsed=1800)
    more = Run(tmp_path, CLAUDE, name="later", resumed=recovery(elapsed_s_carried=1800))
    later = more.end("model_done", "done", 2)
    csv_file = tmp_path / "runs.csv"
    assert M.main(["--csv", str(csv_file), "--merge-resumed", str(first), str(later)]) == 0
    with csv_file.open() as f:
        records = list(csv.DictReader(f))
    assert [(r["run_id"], r["outcome"], r["counts_for_rates"]) for r in records] == [("first", "over_budget", "True")]
    assert not (later / "metrics.json").exists()
    assert not (later / "label.json").exists()
