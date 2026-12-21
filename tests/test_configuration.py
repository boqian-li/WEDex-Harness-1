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


def test_action_descriptions_are_local_to_each_run():
    from we_harness.tools import toolset

    defaults = toolset("multifinger")
    custom = ActionConfig(contact_confirm_steps=1, stall_ratio=.325, max_squeeze_mm=0)
    tools = {t["name"]: t for t in toolset("multifinger", actions=custom)}
    close = tools["close_hand"]
    assert "1 step " in close["description"] and "32.5%" in close["description"]
    assert "0..0 " in close["input_schema"]["properties"]["squeeze_mm"]["description"]
    assert "slip" in close["input_schema"]["properties"]["start_from"]["description"]
    assert toolset("multifinger") == defaults
    assert "40%" in json.dumps(defaults)
    assert "The precheck warns" in tools["set_hand_shape"]["description"]
    strict = toolset("multifinger", actions=ActionConfig(refuse_finger_contact=True))
    assert "The precheck rejects" in json.dumps(strict)


@assembled
@pytest.mark.parametrize("ablation", [None, "no_depth", "no_postures", "no_calibration"])
def test_model_sees_action_overrides(tmp_path, ablation):
    from contextlib import closing
    from we_harness.ablation import audit_text
    from we_harness.backends.reference import ReferenceRobot
    from we_harness.providers.scripted import Scripted
    from we_harness.runner import build_episode

    actions = dict(stall_ratio=.325, contact_lag_deg=9.5, contact_follow_share=.615, contact_confirm_steps=3,
                   until_blocked_ratio=.425, max_off_line_m=.021, hook_hold_lead_deg=7.5, thumb_stage_step=.04,
                   max_squeeze_mm=12.5, keep_reference=True, shape_on_the_way=False)
    cfg = tmp_path / "custom.json"
    cfg.write_text(json.dumps(dict(actions=actions, ablation=ablation, context={"memo_max_chars": 350})))
    with closing(ReferenceRobot()) as robot:
        robot.supports_probe = True
        for mode in ("joint", "tcp"):
            robot.step_mode = mode
            ep = build_episode(backend=robot, embodiment=robot.embodiment, provider=Scripted([]),
                               task="Inspect the tools", output=tmp_path/mode, mode="observation", config=cfg)
            assert all(getattr(ep.ex.cfg, k) == v for k, v in actions.items())
            assert ep.system == (tmp_path/mode/"system_prompt.txt").read_text()
            assert ep.tools == json.loads((tmp_path/mode/"tools.json").read_text())
            interface = ep.system + json.dumps(ep.tools)
            assert "shape_on_the_way" not in interface
            assert "350 characters" in ep.system and "350 characters" in ep.by_name["note"]["description"]
            if ablation:
                assert not audit_text(ep.system, ablation)
            palm = ep.by_name["move_palm"]
            assert "42.5%" in json.dumps(palm)
            assert ("2.1 cm" in ep.system) == (mode == "joint")
            if mode == "joint":
                for name in ("move_palm", "move_both"):
                    props = ep.by_name[name]["input_schema"]["properties"]
                    assert "2.1 cm" in props["allow_arm_swing"]["description"]
            if ablation == "no_postures":
                assert "close_hand" not in ep.by_name and "32.5%" not in ep.system
                continue
            assert "32.5%" in ep.system and "9.5 deg" in ep.system
            assert "The wrist can move" in ep.system
            assert "The wrist can move" in ep.by_name["set_hand_shape"]["description"]
            desc = json.dumps(ep.by_name["close_hand"])
            for value in ("32.5%", "9.5 deg", "61.5%", "3 consecutive steps", "7.5 deg", "0.04", "0..12.5"):
                assert value in desc


@pytest.mark.parametrize("floor", [.0035, 0., -.015])
def test_closing_limit_uses_signed_table_height(floor):
    from types import SimpleNamespace
    from we_harness.actions import Executor

    snap = SimpleNamespace(tcp_p={"right": (0., 0., .1)}, tcp_q={"right": (1., 0., 0., 0.)})
    heights = [("index_tip", floor + .001), ("thumb_tip", floor - .001)]
    backend = SimpleNamespace(finger_over_table=lambda side, commands: heights)
    ex = SimpleNamespace(cfg=ActionConfig(shape_tip_floor_m=floor), backend=backend)
    result = Executor._closing_floor(ex, "right", snap, "pinch_pad_tip", 10., 5., lambda v: v, samples=1)
    assert result["target"] == 10.
    assert f"{floor * 100:g} cm relative to the table" in result["facts"]["target_limited"]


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
