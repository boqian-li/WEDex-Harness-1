"""Run the real episode loop on a simulated robot and inspect the protocol."""
import json
import re
import secrets
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .ablation import audit_run, audit_text, depth_off, _texts
from .context import EpisodeContext
from .preflight import _digit
from .providers.scripted import Scripted
from .runner import build_episode


def _reasoning(obj):
    if isinstance(obj, list):
        return any(map(_reasoning, obj))
    if isinstance(obj, dict):
        return (obj.get("type") in ("reasoning", "thinking", "redacted_thinking")
                or bool(obj.get("thoughtSignature") or obj.get("thought_signature"))
                or any(map(_reasoning, obj.values())))
    return False


class _Monitor:
    """Inspect neutral messages before dispatch and count only replies actually received."""
    def __init__(self, provider, ablation):
        self.client = provider
        self.ablation = ablation
        self.evidence = None
        self.leaks = 0
        self.requests = self.replays = self.missing_usage = 0
        self.usage = {}

    def __getattr__(self, key):
        return getattr(self.client, key)

    def complete(self, system, tools, messages, segment):
        self.requests += 1
        if self.ablation:
            self.leaks += sum(bool(audit_text(t, self.ablation)) for t in _texts(messages))
        self.client.evidence = self.evidence
        answer = self.client.complete(system, tools, messages, segment)
        if any(_reasoning(m.get("raw")) for m in messages if m["role"] == "assistant"):
            self.replays += 1
        for field, value in answer.usage.items():
            if type(value) in (int, float):
                self.usage[field] = self.usage.get(field, 0) + value
        if any(type(answer.usage.get(k)) is not int or answer.usage[k] < 0
               for k in ("input_tokens", "output_tokens")) or not answer.usage.get("input_tokens"):
            self.missing_usage += 1
        return answer


def run_full(client, config, scene_config=None, reset_config=None):
    from .backends.reference import CONFIG, RESET_PATH, ReferenceRobot
    from .settings import read_harness
    h = read_harness(config)
    ab = h.get("ablation")
    n = h["context"]["segment_decisions"] + 1
    if n < 3 or n > 11 or (h["budget"]["max_decisions"] or n) < n:
        raise ValueError("Full check needs 2–10 turns per segment and room for a rotation")
    if h["context"]["max_restarts"] < 1:
        raise ValueError("Full check requires one context restart")
    code = "".join(secrets.choice("123456789") for _ in range(3))
    offline = client is None
    task = (f"Run an interface test. On decisions 1 through {n-1}, call only note with the current "
            f"decision number as text. On decision {n}, call only done with the claim 'complete'.")
    script = [("note", {"text": code})] + [("note", {"text":str(i)}) for i in range(1, n)]
    script += [("done", {"claim":"complete"}), ("note", {"text":"ok"}), ("note", {"text":"ok"})]
    monitor = _Monitor(client or Scripted(script, max_output_tokens=32000), ab)
    checks = {}
    report = dict(mode="scripted" if offline else "api", suite="full", ok=False,
                  condition=ab or "full", checks=checks, usage=monitor.usage)
    stage = "setup"
    old_sink = monitor.client.evidence
    try:
        with TemporaryDirectory(prefix="wedex-check-") as tmp, closing(
            ReferenceRobot(scene_config=scene_config or CONFIG, reset_config=reset_config or RESET_PATH)
        ) as robot:
            root = Path(tmp) / "episode"
            ep = build_episode(backend=robot, provider=monitor, task=task, output=root,
                               embodiment=robot.embodiment, config=config)
            report["tools"] = len(ep.tools)
            stage = "images"
            parts = [{"type":"text", "text":"Read the three digits in order. Call only note with those digits."}]
            for i, d in enumerate(code):
                image = _digit(str(i), d)
                parts.append({"type":"image", "camera":image.camera, "jpeg":image.jpeg})
            reply = monitor.complete(ep.system, ep.tools, [{"role":"user", "parts":parts}], 0)
            calls = reply.tool_calls
            checks[stage] = (not ep._invalid(calls) and len(calls) == 1 and calls[0].name == "note"
                             and "".join(re.findall(r"\d", calls[0].arguments["text"])) == code)
            if not checks[stage]:
                report["failed"] = stage
                return report

            stage = "episode"
            ep.stop_after = n
            result = ep.run()
            report.update(turns=result.decisions, segments=result.segments, outcome=result.outcome)
            checks[stage] = (result.outcome == "model_done" and result.decisions == n and not result.restarts)
            if not checks[stage]:
                report["failed"] = stage
                return report
            rows = [json.loads(line) for line in (root / "turns.jsonl").read_text().splitlines()]
            turns = [r for r in rows if "results" in r]
            checks["observations"] = all(len(ep.ex.frames[i]) == 3 for i in range(1, n+1))
            checks["scan"] = (not any(r.get("auto") for r in rows) if depth_off(ab) else
                              any(r.get("auto") == "scan_scene" and r["report"].get("ok") for r in rows))
            checks["tools"] = (len(turns) == n and all(not r.get("invalid") and len(r["results"]) == 1
                                and r["results"][0]["ok"] and r["results"][0]["name"] == name
                                for r, (name, _) in zip(turns, script[1:n+1])))
            checks["rotation"] = (result.segments == 2 and ep.ctx.current.reason == "rotation" and
                                  ep.ctx.current.first_decision == n and "[decision 1]" in
                                  "".join(p["text"] for p in ep.ctx.current.messages[0]["parts"] if p["type"] == "text"))
            report["reasoning_replays"] = monitor.replays

            for stage in ("restart", "long_log"):
                ctx = EpisodeContext("Call only note with the word ok.", ep.ctx.config)
                ctx.reference_parts = ep.ctx.reference_parts
                ctx.memo = ep.ctx.memo
                if stage == "restart":
                    ctx.log = list(ep.ctx.log[:-1])
                    if not ctx.restart_after_error(ep._last_obs, "preflight"):
                        raise ValueError("No restart available")
                else:
                    ctx.log = [re.sub(r"^\[decision \d+\]", f"[decision {i+1}]", ep.ctx.log[i % (n-1)])
                               for i in range(199)]
                    ctx.begin(ep._observe(200), reason="rotation")
                    report["log_entries"] = len(ctx.log)
                    if not ctx.log[-1].startswith("[decision 199]"):
                        raise ValueError("Long history numbering")
                reply = monitor.complete(ep.system, ep.tools, ctx.messages(), 0)
                checks[stage] = not ep._invalid(reply.tool_calls) and len(reply.tool_calls) == 1 and reply.tool_calls[0].name == "note"
            if ab:
                checks["ablation"] = not monitor.leaks and not audit_run(root, ab)
            if not offline:
                checks["usage"] = not monitor.missing_usage
            report["ok"] = all(checks.values())
            if not report["ok"]:
                report["failed"] = next(k for k,v in checks.items() if not v)
    except Exception as exc:
        report.update(failed=stage, error=type(exc).__name__)
    finally:
        monitor.client.evidence = old_sink
        report["requests"] = monitor.requests
    return report
