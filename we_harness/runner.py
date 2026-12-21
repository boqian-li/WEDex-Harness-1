"""Build an episode with explicit robot and model dependencies."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from . import HARNESS_ROOT
from .ablation import ABLATIONS, tools_for
from .actions import ActionConfig, Executor
from .backends import Backend
from .context import ContextConfig, EpisodeContext
from .evidence import Evidence
from .loop import Budget, Episode
from .metrics import write_metrics
from .prompt import system_prompt
from .providers.base import Provider
from .tools import toolset


def build_episode(*, backend: Backend, provider: Provider, task: str, embodiment: dict,
                  output: Path, task_id: str | None = None, category: str | None = None,
                  repeat: int | None = None, max_decisions: int | None = None, mode: str = "run",
                  config: Path = HARNESS_ROOT / "configs/harness.v2.json") -> Episode:
    """Build from trusted local inputs. The adapter owns motion authorization and interlocks."""
    from we_robot.kinematics import REFERENCE
    if mode not in {"run", "simulation", "observation"}:
        raise ValueError("Expected run, simulation or observation mode")
    if not REFERENCE or not backend.envelope:
        raise ValueError("A reference-layout URDF and a validated robot safety envelope are required")
    from .backends.contract import validate_backend
    from .settings import read_harness
    h = read_harness(config)
    if max_decisions is not None:
        if max_decisions < 1:
            raise ValueError("Expected a positive decision limit")
        h["budget"]["max_decisions"] = min(max_decisions, h["budget"].get("max_decisions") or max_decisions)
    condition, ablation = h["hand_condition"], h.get("ablation")
    if ablation and ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation {ablation}")
    budget = Budget(**h["budget"])
    env = backend.envelope
    embodiment = deepcopy(embodiment)
    embodiment["table_z_m"] = env["table_z"] if "table_z" in env else backend.table_z
    embodiment["arms"]["workspace_box_m"] = {"min": env["box_min"], "max": env["box_max"]}
    rules = embodiment["rules"]
    if env.get("max_tcp_speed_m_s") is not None:
        cap = env["max_tcp_speed_m_s"]
        rules["max_tcp_speed_m_s"] = min(cap, rules.get("max_tcp_speed_m_s", cap))
    for key, field in (("tip_floor_m", "fingertip_min_height_over_table_m"),
                       ("housing_floor_m", "wrist_camera_min_height_over_table_m"),
                       ("min_hand_gap_m", "hands_min_gap_m")):
        if env.get(key) is not None:
            rules[field] = env[key]
    for key, field in (("body_floor_m", "body_min_height_over_table_m"),
                       ("min_hand_cross_gap_m", "hand_cross_gap_m"), ("min_arms_gap_m", "arm_cross_gap_m")):
        value = getattr(backend, key, None)
        if value is not None:
            rules[field] = value
    from .ablation import depth_off
    if not depth_off(ablation) and getattr(backend, "perception_note", None):
        rules["note"] += ". " + backend.perception_note
    validate_backend(backend, embodiment, require_depth=not depth_off(ablation))
    executor = Executor(backend, condition=condition, config=ActionConfig(**h["actions"]), ablation=ablation)
    cartesian = getattr(backend, "step_mode", "") != "joint"
    system = system_prompt(HARNESS_ROOT / h["system_prompt"], embodiment, executor.library,
                           condition, budget.max_decisions, budget.max_minutes, provider.max_output_tokens, ablation,
                           cartesian=cartesian)
    memo = h["context"]["memo_max_chars"]
    system = system.replace("up to 2000 characters", f"up to {memo} characters")
    tools = deepcopy(tools_for(toolset(condition), ablation))
    for spec in tools:
        if spec["name"] == "note":
            spec["description"] = spec["description"].replace("at most 2000 characters", f"at most {memo} characters")
    gone = set(h.get("exclude_tools") or [])
    if gone - {t["name"] for t in tools}:
        raise ValueError("Unknown excluded tool")
    if cartesian:
        from .cartesian import adapt_tools
        adapt_tools(tools, backend, executor.cfg.step_m)
        gone.update(("move_both", "set_arm_joints"))
    tools = [t for t in tools if t["name"] not in gone]
    ctx = EpisodeContext(task, ContextConfig(**h["context"]))
    if h.get("reference_sheet") and ablation != "no_postures":
        ctx.reference_parts = [
            {"type": "text", "text": "[image: posture reference sheet — a fixed drawing, NOT a camera view. It shows, on the "
             "right hand, where each posture's reference point is (the point `move_palm` moves) and "
             "the hand's palm-normal and finger-direction arrows used in the state.]"},
            {"type": "image", "camera": "posture_reference_sheet", "jpeg": (HARNESS_ROOT / h["reference_sheet"]).read_bytes()}]
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    # A custom output path can be inside a checkout, outside the usual outputs/ tree.
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    evidence = Evidence(output)
    if hasattr(backend, "ego_depth"):
        backend.depth_sink = output / "depth"
    evidence.provenance({"harness": h}, {"mode": mode, "task": task, "task_id": task_id, "category": category,
                        "repeat": repeat, "provider": provider.describe(),
                        "backend": {"backend": backend.name},
                        "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest()})
    evidence.write_json("tools.json", tools)
    (output / "system_prompt.txt").write_text(system)
    return Episode(task=task, provider=provider, backend=backend, executor=executor, system=system,
                   tools=tools, context=ctx, budget=budget, evidence=evidence)


def simulate(output: Path, *, provider=None, seed=0, video=False, task="keyboard", segmentation="render",
             max_decisions=None, tool_tour=False, scene_config=None, reset_config=None,
             config=HARNESS_ROOT / "configs/harness.v2.json"):
    """Run the main harness on the simulated keyboard and score the observed contacts separately."""
    if output.exists():
        raise FileExistsError(output)
    from .backends.reference import CONFIG, RESET_PATH, ReferenceRobot
    if task != "keyboard" or segmentation not in ("render", "sam2"):
        raise ValueError("Unknown task or segmentation mode")
    from .settings import check_play_mode
    check_play_mode(config, has_model=provider is not None, tool_tour=tool_tour)
    backend = ReferenceRobot(seed=seed, segmentation=segmentation,
                             scene_config=scene_config or CONFIG, reset_config=reset_config or RESET_PATH)
    try:
        client = provider
        if client is None:
            from .keyboard_demo import play
            client = play()
        instruction = backend.keys.task
        if tool_tour:
            instruction += backend.keys.tour
        ep = build_episode(backend=backend, provider=client, task=instruction, output=output,
                           embodiment=backend.embodiment, task_id=task, category="simulation", repeat=1, mode="simulation",
                           max_decisions=max_decisions, config=config)
        ep.ev.write_json("scene.json", {"seed": seed, "targets": {s:p.tolist() for s,p in backend.targets.items()},
                                        "segmentation": segmentation, "table_z_m": backend.table_z,
                                        "cameras": backend.views, "reset": backend.reset_config,
                                        "arms": backend.embodiment["arms"],
                                        "mode": "kinematic"})
        result = ep.run()
        write_metrics(output)
        log = output / "turns.jsonl"
        turns = [json.loads(row) for row in log.read_text().splitlines()] if log.exists() else []
        steps = [r["report"] for row in turns for r in row.get("results", [])
                 if r["name"] == "move_palm" and isinstance(r.get("report"), dict)]
        checks = dict(**backend.keys.finish(backend), tool_tour=tool_tour)
        passed = checks["chord"] and checks["released"]
        scan = next((row["report"] for row in turns if row.get("auto") == "scan_scene"), {})
        from .ablation import depth_off
        vision_ok = depth_off(ep.ex.ablation) or (bool(scan.get("ok")) and not any("scene_update_error" in row for row in turns)
                     and (not backend.sam or (backend.sam.calls > 0 and backend.sam.errors == 0)))
        report = {"ok": vision_ok and passed and result.outcome == "model_done", "task_success": passed,
                  "provider": client.name, "backend": backend.name, "outcome": result.outcome,
                  "task": task, "segmentation": segmentation, "table_z_m": backend.table_z,
                  "scene_ok": vision_ok, "sam_requests": backend.sam.calls if backend.sam else 0,
                  "sam_errors": backend.sam.errors if backend.sam else 0,
                  "tools_used": sorted({r["name"] for row in turns for r in row.get("results", []) if r["ok"]}),
                  **checks, "joints": backend.m.njnt, "turns": result.decisions, "tools": len(ep.tools),
                  "seed": seed, "stages_completed": backend.stage,
                  "touches": backend.touches, "events": backend.events,
                  "probe_steps": [s["steps"] for s in steps if s.get("stop") == "blocked" and "steps" in s]}
        ep.ev.write_json("simulation.json", report)
        if video:
            import numpy as np
            np.save(output / "sim-poses.npy", backend.trajectory)
            backend.video(output / (task+".mp4"))
        return report
    finally:
        backend.close()
