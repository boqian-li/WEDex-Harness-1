import json
from dataclasses import fields
import pytest
from we_harness import HARNESS_ROOT
from we_harness.actions import ActionConfig
from we_harness.context import ContextConfig
from we_harness.loop import Budget
from we_harness.settings import read_harness
from we_robot.kinematics import REFERENCE, URDF
from we_robot.planning import validate_planning

CONFIG = HARNESS_ROOT / "configs"
assembled = pytest.mark.skipif(not REFERENCE or URDF != HARNESS_ROOT/"assets/local/robot.urdf",
                               reason="Needs the reference assembly")


def test_presets_are_complete():
    main = read_harness(CONFIG / "harness.v2.json")
    for path in CONFIG.glob("harness.v2*.json"):
        raw = json.loads(path.read_text())
        for section, cls in (("budget", Budget), ("context", ContextConfig), ("actions", ActionConfig)):
            assert set(raw[section]) == {f.name for f in fields(cls)}
            assert raw[section] == main[section]
    assert main["budget"]["max_decisions"] is None
    assert main["actions"]["stall_mm"] == 10 and main["actions"]["trajectory"] == "continuous"
    assert json.loads((CONFIG/"hardware-example/backend.json").read_text())["step_mode"] == "joint"
    assert json.loads((CONFIG/"backend-tcp.json").read_text())["step_mode"] == "tcp"
    for name in ("simulation.json", "hardware-example/robot.json"):
        plan = json.loads((CONFIG/name).read_text())["arms"]["planning"]
        validate_planning(plan)
        with pytest.raises(ValueError):
            validate_planning(dict(plan, max_path_seg_deg=0))


def test_keyboard_modes(tmp_path):
    from we_harness.runner import simulate
    from we_harness.settings import check_play_mode

    for config in CONFIG.glob("harness.v2-no-*.json"):
        check_play_mode(config, has_model=True, tool_tour=False)
        with pytest.raises(ValueError, match="free play"):
            simulate(tmp_path / "script", config=config)
        with pytest.raises(ValueError, match="free play"):
            simulate(tmp_path / "tour", provider=object(), tool_tour=True, config=config)
    with pytest.raises(ValueError, match="requires --model"):
        simulate(tmp_path / "offline", tool_tour=True)


def test_local_override(tmp_path):
    f = tmp_path / "custom.json"
    f.write_text('{"context":{"memo_max_chars":300}}')
    c = read_harness(f)
    assert c["context"]["memo_max_chars"] == 300
    assert c["budget"]["max_minutes"] == 40 and c["actions"]["stall_mm"] == 10
    for bad in ({"step_m":0}, {"typo":0}, {"stage_lifts_m":[]}, {"trajectory":"other"}, {"max_steps":False}):
        f.write_text(json.dumps({"actions":bad}))
        with pytest.raises(ValueError):
            read_harness(f)


@assembled
@pytest.mark.parametrize("suffix,count", [("",15),("-no-depth",13),("-no-postures",12),("-no-calibration",12)])
def test_full_check(suffix, count):
    from we_harness.full_check import run_full
    out = run_full(None, CONFIG / f"harness.v2{suffix}.json")
    assert out["ok"] and out["tools"] == count, out
    assert out["requests"] == 7 and out["segments"] == 2 and out["log_entries"] == 199
    assert out["reasoning_replays"] == 0 and "usage" not in out["checks"]


def test_hardware_checker():
    from types import SimpleNamespace
    from we_harness.actions import Executor
    checker = SimpleNamespace(clearance=lambda q: (0.01, None), path_clearance=lambda a,b: (0.01, None))
    backend = SimpleNamespace(finger_collision_checker=lambda side: checker if side == "left" else None)
    executor = SimpleNamespace(backend=backend)
    assert Executor._finger_checker(executor, "left") is checker
    with pytest.raises(TypeError):
        Executor._finger_checker(executor, "right")


@assembled
def test_calibrated_hand_preserves_pad_centres(tmp_path, monkeypatch):
    from we_robot import kinematics
    from we_robot.commissioning.fitting import write_model
    from we_robot.hands.fingertip_ik import _reference_tip
    out = tmp_path / "mounted.urdf"
    write_model({s: {"adopted_link7_mm": [1, 0, -1]} for s in ("left", "right")}, out)
    monkeypatch.setattr(kinematics, "URDF", out)
    for side in ("left", "right"):
        for finger in kinematics.FINGERS:
            assert _reference_tip(side, finger)


@assembled
def test_keyboard_cli_defaults_match_python(monkeypatch, tmp_path):
    import inspect
    import sys
    from unittest.mock import Mock
    from we_harness import __main__ as cli, providers, runner

    task = inspect.signature(runner.simulate).parameters["task"].default
    assert task == "keyboard"
    run = Mock(return_value={"ok": True})
    make = Mock()
    monkeypatch.setattr(runner, "simulate", run)
    monkeypatch.setattr(providers, "make", make)
    for options in ([], ["--model", "astra-6-3-high"], ["--model", "astra-6-3-high", "--tool-tour"]):
        monkeypatch.setattr(sys, "argv", ["we_harness", "sim", "--out", str(tmp_path / "run"), *options])
        assert cli.main() == 0
        args = run.call_args.kwargs
        assert args["task"] == task
        assert args["provider"] is (make.return_value if options else None)
        assert args["tool_tour"] == ("--tool-tour" in options)


@assembled
@pytest.mark.parametrize("suffix,count", [("",13), ("-no-depth",11), ("-no-postures",10), ("-no-calibration",10)])
def test_cartesian_tools(tmp_path, suffix, count):
    from contextlib import closing
    from we_harness.ablation import audit_text
    from we_harness.backends.reference import ReferenceRobot
    from we_harness.providers.scripted import Scripted
    from we_harness.runner import build_episode
    from we_harness.types import ToolCall

    with closing(ReferenceRobot()) as robot:
        def build(name):
            return build_episode(backend=robot, embodiment=robot.embodiment, provider=Scripted([]),
                                 task="Check the tool list", output=tmp_path/name, mode="observation",
                                 config=CONFIG / f"harness.v2{suffix}.json")

        robot.step_mode = "tcp"
        ep = build("tcp")
        assert len(ep.tools) == count
        interface = ep.system + json.dumps(ep.tools)
        for word in ("move_both", "set_arm_joints", "press_mm", "until_blocked_mm",
                     "shape_on_the_way", "allow_arm_swing", "wrist_turn", "`via`", "`assume`"):
            assert word not in interface
        if ep.ex.ablation:
            assert not audit_text(ep.system, ep.ex.ablation)
        for tool in ep.tools:
            schema = tool["input_schema"]
            assert set(schema["properties"]) == set(schema["required"])
        palm = ep.by_name["move_palm"]["input_schema"]["properties"]
        assert not {"dry_run", "via", "assume"} & palm.keys()
        assert "dry_run" in ep.by_name["set_hand_joints"]["input_schema"]["properties"]
        # A request for an unsupported preview must never become a real move.
        args = dict(hand="right", reference="tcp", by=[0,0,.01])
        assert not ep._invalid([ToolCall("1", "move_palm", args.copy())])
        for key, value in (("dry_run", True), ("press_mm", 2), ("until_blocked_mm", 2)):
            assert ep._invalid([ToolCall("2", "move_palm", {**args, key: value})])

        robot.supports_probe = True
        probe = build("probe")
        assert not probe._invalid([ToolCall("3", "move_palm", dict(args, until_blocked_mm=2))])
        assert "press_mm" not in probe.by_name["move_palm"]["input_schema"]["properties"]

        robot.step_mode = "joint"
        joint = build("joint")
        assert {"move_both", "set_arm_joints"} <= joint.by_name.keys()
        assert {"dry_run", "press_mm", "via"} <= joint.by_name["move_palm"]["input_schema"]["properties"].keys()
