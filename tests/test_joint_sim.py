"""Exercise the public adapter through the same executor used by API providers."""
import json

import numpy as np
import pytest

from scripts.download_assets import LOCAL
from we_harness.backends.reference import ReferenceRobot
from we_harness.geometry import project
from we_harness.providers.scripted import Scripted
from we_harness.runner import build_episode, simulate
from we_harness.types import ToolCall
from we_robot.kinematics import REFERENCE, URDF

pytestmark = pytest.mark.skipif(not REFERENCE or URDF != LOCAL / "robot.urdf", reason="Needs public assembly")


@pytest.fixture
def robot():
    adapter = ReferenceRobot()
    try:
        yield adapter
    finally:
        adapter.close()


def test_refusal_before_first_waypoint(robot):
    q = robot.arm_joints("left")
    start = robot.d.qpos.copy()
    for paths in ({"left": [q+.005, q+10]}, {"left": [q], "right": [q, q]}, {"left": [q, q*np.nan]}):
        outcome = robot.step_path(paths)
        assert not outcome.executed and outcome.refusal
        np.testing.assert_array_equal(robot.d.qpos, start)
        np.testing.assert_array_equal(robot.command, start)


def test_reference_hand_facts_follow_the_configuration(robot):
    import json
    from we_harness import HARNESS_ROOT
    from we_harness.ablation import audit_text
    from we_harness.prompt import system_prompt
    from we_robot.hands.library import PostureLibrary

    library = PostureLibrary.load()
    setup = robot.embodiment.copy()
    setup["hands"] = json.loads((HARNESS_ROOT / "configs/hardware-example/robot.json").read_text())["hands"]
    facts = setup["hands"]["measured"]
    template = HARNESS_ROOT / "prompts/system.v4.md"

    for condition in (None, "no_depth", "no_postures", "no_calibration"):
        text = system_prompt(template, setup, library, "multifinger", None, 40, ablation=condition)
        assert setup["hands"]["gloves"] in text
        assert all(fact in text for fact in facts)
        assert ("when marking a point in an image" in text) == (condition != "no_calibration")
        assert ("These distances are estimates" in text) == (condition in (None, "no_postures"))
        if condition:
            assert not audit_text(text, condition)

    setup["hands"].update(gloves="Bare fingers", measured=[])
    text = system_prompt(template, setup, library, "multifinger", None, 40)
    assert "Bare fingers" in text and "knit" not in text
    assert all(fact not in text for fact in facts)


def test_prompt_tracks_safety_envelope(robot, tmp_path):
    robot.envelope.update(max_tcp_speed_m_s=.005, min_hand_gap_m=.012, housing_floor_m=.0105)
    robot.min_hand_cross_gap_m = .0025
    robot.min_arms_gap_m = .0055
    robot.body_floor_m = .0035
    for floor, expected in [
        (.003, "Each fingertip stays at least 0.3 cm above the table surface"),
        (0, "No fingertip may go below the table surface"),
        (-.015, "A fingertip may go at most 1.5 cm below the table surface"),
    ]:
        robot.envelope["tip_floor_m"] = floor
        ep = build_episode(backend=robot, provider=Scripted([]), task=robot.keys.task,
                           embodiment=robot.embodiment, output=tmp_path/str(floor), mode="observation")
        assert "moves at most 0.5 cm/s" in ep.system
        assert "stay at least 1.2 cm apart" in ep.system
        assert "keeps at least 2.5 mm" in ep.system
        assert "keep at least 5.5 mm" in ep.system
        assert "optical centre stays at least 1.05 cm" in ep.system
        assert "palm may go below 0.35 cm" in ep.system
        assert expected in ep.system


def test_full_tools(robot, tmp_path):
    ep = build_episode(backend=robot, provider=Scripted([], max_output_tokens=32000), task=robot.keys.task,
                       embodiment=robot.embodiment, output=tmp_path/"full")
    assert ep.budget.max_minutes == 40 and ep.budget.max_decisions is None
    assert len(ep.ctx.reference_parts[1]["jpeg"]) > 10000
    assert len(ep.system) > 50000
    ex = ep.ex
    snap = robot.snapshot()
    ex.decision = 2
    ex.frames[1] = snap.images
    ex.refresh_scene(2)
    tested = set()

    def run(tool, **args):
        ret = ex.run(ToolCall("check", tool, args), ep.ctx.set_memo)
        assert ret.ok, (tool, ret.report)
        tested.add(tool)
        return ret.report

    pixel = project(snap.cameras["ego_camera"], robot.targets["blue"])
    run("locate", name="target", views=[dict(camera="ego_camera", pixel=pixel)])
    np.testing.assert_allclose(ex.state.points["target"], robot.targets["blue"], atol=.003)
    assert run("scan_scene")["objects"]
    run("measure_object", name="blue_key", pixels=[pixel], camera="ego_camera")
    run("recall", decision=1, cameras=["wrist_right"])
    run("posture_sheet", posture="point")
    run("note", text="Measured the blue key.")
    motion = dict(reference="tcp", by=[0,0,.01])
    before = robot.d.qpos.copy()
    run("move_palm", hand="left", **motion, dry_run=True)
    run("move_both", left=motion, right=motion, dry_run=True)
    np.testing.assert_array_equal(before, robot.d.qpos)
    run("move_both", left=motion, right=motion, dry_run=False)
    moved = robot.snapshot()
    for side in ("left", "right"):
        np.testing.assert_allclose(moved.tcp_p[side]-snap.tcp_p[side], [0,0,.01], atol=.001)
        assert not np.allclose(moved.cameras["wrist_"+side].T_world_optical,
                               snap.cameras["wrist_"+side].T_world_optical)
    run("set_arm_joints", hand="right", joints_deg=[1,0,0,0,0,0,0], relative=True)
    run("set_hand_joints", hand="right", finger="index_finger", joints_deg=[8,0,4,4])
    run("move_fingertip", hand="right", finger="index_finger", target=[.001,0,0], relative=True, dry_run=True)
    run("set_hand_shape", hand="right", posture="pinch_side", value=40)
    run("close_hand", hand="right", posture="pinch_side", target=30)
    run("give_up", reason="Check")
    run("done", claim="Check")
    assert tested == {tool["name"] for tool in ep.tools}


def test_camera_frames_and_wrist_limits(robot):
    import cv2
    from we_harness.backends.contract import validate_snapshot
    snap = robot.snapshot()
    validate_snapshot(snap)
    for image in snap.images:
        wrist = image.camera.startswith("wrist_")
        expected = (720, 1280) if wrist else (480, 640)
        jpeg = cv2.imdecode(np.frombuffer(image.jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert jpeg.shape[:2] == expected == (image.height, image.width)
        link = image.camera.replace("wrist_", "wrist_camera_") if wrist else "top_camera"
        camera = snap.cameras[image.camera]
        body = robot.d.body(link)
        np.testing.assert_allclose(camera.T_world_optical[:3,2], body.xmat.reshape(3,3)[:,0], atol=1e-7)
        assert np.linalg.norm(camera.T_world_optical[:3,3]-body.xpos) < .004
    before = robot.d.qpos.copy()
    q = robot.arm_joints("right")
    q[-2:] = np.radians([45, 70])
    assert "coupled wrist" in robot.check_arm_path("right", [q])
    assert not robot.step_arm_joints("right", q).executed
    np.testing.assert_array_equal(robot.d.qpos, before)


def test_benchmark_reset(robot):
    from we_robot.hands.library import PostureLibrary
    library = PostureLibrary.load()
    for side, arm in (("left",[78.8,-49.6,-87.5,-97.8,3.4,9.1,-24.1]),
                      ("right",[-74.8,-50.5,86.8,-96.4,-4.1,9.3,23.9])):
        np.testing.assert_allclose(np.degrees(robot.arm_joints(side)), arm)
        np.testing.assert_allclose(robot.hand_command_deg(side), library.joints_deg(side,"open"))
    assert not robot.check_path([(robot.arm_now(),robot._hands())]*2)
    robot.d.qpos[robot.arms["left"][-2:]] = np.radians([44.,49.])
    assert any("coupled wrist" in message for message in robot.near_joint_limits("left"))


def test_read_score_and_chord(tmp_path):
    from we_harness.keyboard_demo import read_score
    output = tmp_path / "keyboard"
    result = simulate(output)
    assert result["task"] == "keyboard" and result["joints"] == 54 and result["tools"] == 15
    assert (output / ".gitignore").read_text().strip() == "*"
    assert (output / "depth/0001.npy").is_file()
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["judgment"]["success"] is None
    assert metrics["run"]["mode"] == "simulation" and not metrics["end"]["counts_for_rates"]
    with pytest.raises(FileExistsError):
        simulate(output)
    assert result["ok"] and result["chord"] and result["released"]
    assert result["mistakes"] == 0 and result["stages_completed"] == 5
    assert [t["surface"] for t in result["touches"]] == result["score"] + ["red", "blue"]
    assert all("index_finger" in t["link"] for t in result["touches"])
    turns = [json.loads(line) for line in (output / "turns.jsonl").read_text().splitlines()]
    assert turns[0]["auto"] == "scan_scene" and turns[0]["report"]["objects"]
    presses = [r["report"] for turn in turns for r in turn.get("results", [])
               if r["name"] == "move_palm" and r["report"].get("stop") == "blocked"]
    assert len(presses) == 6
    for press in presses:
        probe = press["until_blocked"]
        assert probe["step_mm"] == 2 and 1 < len(press["_step_log_mm"]) < probe["steps_planned"]
        commanded, moved = press["_step_log_mm"][-1]
        assert 0 < commanded <= 2 and moved < commanded / 2
    assert len(result["tools_used"]) >= 11
    assert result["score"] == ["gold","blue","red","green"]
    assert [e["key"] for e in result["events"]] == result["score"] + ["red","blue"]
    assert result["events"][-1]["held"] == ["red","blue"]
    with pytest.raises(ValueError):
        read_score((output/"frames/024/ego_camera.jpg").read_bytes())


def test_keyboard_claim_without_notes(tmp_path):
    client = Scripted([("done", {"claim": "Finished."})])
    result = simulate(tmp_path / "silent", provider=client, task="keyboard")
    assert result["outcome"] == "model_done" and result["stages_completed"] == 0
    assert not result["task_success"] and not result["ok"] and not result["events"] and not result["chord"]


def test_keyboard_wrong_notes_and_chord(monkeypatch):
    import mujoco as mj
    from types import SimpleNamespace
    player = ReferenceRobot()
    try:
        board = player.keys
        gap = {}
        monkeypatch.setattr(mj, "mj_geomDistance", lambda m,d,k,f,*args: gap.get(k, .02))

        def press(name, finger):
            key = player.m.geom(name).id
            body = player.m.body(finger + "_distal")
            geom = int(np.flatnonzero(player.m.geom_bodyid == body.id)[0])
            gap[key] = 0.
            board.update(player, [SimpleNamespace(geom=[key,geom], pos=[0,0,board.top])])

        def lift():
            gap.clear()
            board.update(player)

        press("gold", "l_middle_finger")
        assert player.stage == 0 and board.mistakes == 1
        lift()
        press("gold", "l_index_finger")
        press("gold", "l_index_finger")
        assert player.stage == 1
        lift()
        press("green", "r_index_finger")
        assert player.stage == 0 and board.mistakes == 2
        lift()
        for i in board.score:
            press(board.names[i], "l_index_finger" if i < 2 else "r_index_finger")
            lift()
        press("blue", "r_index_finger")
        lift()
        press("red", "l_index_finger")
        assert player.stage == 4
        press("blue", "r_index_finger")
        assert player.stage == 5 and not board.finish(player)["released"]
        lift()
        assert board.finish(player)["released"]
    finally:
        player.close()


@pytest.mark.parametrize("failure", ["missing_view", "corrupt_view", "observation_fault", "before_motion", "after_motion"])
def test_feedback_failure_during_episode(robot, tmp_path, monkeypatch, failure):
    """A fault after startup must not allow a later 'done' to win."""
    move = ("set_arm_joints", dict(hand="right", joints_deg=[1, 0, 0, 0, 0, 0, 0], relative=True,
                                  assume=[], dry_run=False))
    done = ("done", {"claim": "finished"})
    provider = Scripted([("note", {"text": "first view"}), [move, done]], max_output_tokens=32000)
    ep = build_episode(backend=robot, provider=provider, task=robot.keys.task, embodiment=robot.embodiment,
                       output=tmp_path/"run")
    read = robot.snapshot
    sent = []
    execute = robot.step_path

    def step(*args, **kwargs):
        sent.append(True)
        return execute(*args, **kwargs)

    def snapshot(with_images=True):
        snap = read(with_images=with_images)
        if provider.i == 1 and with_images:
            if failure == "missing_view":
                snap.images.pop()
            elif failure == "corrupt_view":
                snap.images[0].jpeg = b"broken"
            elif failure == "observation_fault":
                snap.faults.append("stale camera")
        if (provider.i == 2 and failure == "before_motion") or (sent and failure == "after_motion"):
            snap.faults.append("controller stopped")
        return snap

    monkeypatch.setattr(robot, "snapshot", snapshot)
    monkeypatch.setattr(robot, "step_path", step)
    result = ep.run()
    if failure in {"before_motion", "after_motion"}:
        assert len(sent) == int(failure == "after_motion")
        assert result.outcome == "safety_stop"
    else:
        assert not sent and provider.i == 1
        assert result.outcome == "infra_failure"
    assert result.claim is None


def test_joint_path_partial_refusal(robot, tmp_path, monkeypatch):
    from we_harness.backends.base import StepOutcome

    ep = build_episode(backend=robot, provider=Scripted([], max_output_tokens=32000), task=robot.keys.task,
                       embodiment=robot.embodiment, output=tmp_path/"run")
    execute = robot.step_arm_path

    def partial(side, qs, note=""):
        assert len(qs) > 1
        assert execute(side, qs[:1], note).executed
        return StepOutcome(True, "second segment refused",
                           detail={"refused_after_waypoints": 1, "of": len(qs)})

    monkeypatch.setattr(robot, "step_arm_path", partial)
    result = ep.ex.run(ToolCall("1", "set_arm_joints", dict(hand="right", relative=True,
                               joints_deg=[10, 0, 0, 0, 0, 0, 0])), ep.ctx.set_memo)
    assert result.report["stop"] == "ended_short"
    assert not result.ok and "second segment refused" in result.report["detail"]


@pytest.mark.parametrize("options", [{}, {"press_mm": None}, {"press_mm": 0}])
def test_probe_keeps_last_command_on_contact(robot, tmp_path, monkeypatch, options):
    from we_harness.backends.base import StepOutcome

    ep = build_episode(backend=robot, provider=Scripted([]), task=robot.keys.task,
                       embodiment=robot.embodiment, output=tmp_path/"run")
    sent = []

    def stalled(*args, **kwargs):
        sent.append("step")
        return StepOutcome(True, detail={"last_stop": {"progress": 0.}})

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected follow-up command")

    monkeypatch.setattr(robot, "step_path", stalled)
    monkeypatch.setattr(robot, "hold_at", unexpected)
    monkeypatch.setattr(robot, "step_arm_path", unexpected)
    monkeypatch.setattr(robot, "hold_where_it_is", unexpected)
    args = dict(hand="right", reference="tcp", by=[0, 0, -.01], until_blocked_mm=2., **options)
    result = ep.ex.run(ToolCall("1", "move_palm", args), ep.ctx.set_memo)
    assert result.ok and result.report["stop"] == "blocked"
    assert result.report["hold"]["re_commanded"] is False
    assert sent == ["step"]


@pytest.mark.parametrize("mode", ["press", "correction", "fault_after_path"])
def test_no_followup_after_stop(robot, tmp_path, monkeypatch, mode):
    from we_harness.backends.base import StepOutcome

    ep = build_episode(backend=robot, provider=Scripted([], max_output_tokens=32000), task=robot.keys.task,
                       embodiment=robot.embodiment, output=tmp_path/"run")
    events = []
    read = robot.snapshot

    def snapshot(with_images=True):
        snap = read(with_images=with_images)
        if events and mode == "fault_after_path":
            snap.faults.append("loss of control")
        return snap

    def stalled(*args, **kw):
        events.append("path")
        return StepOutcome(True, detail={"last_stop": {"progress": 0.}} if mode == "press" else {})

    def stopped(*args, **kw):
        events.append("stop")
        return StepOutcome(False, "safety gate latched", safety_stop=True)

    monkeypatch.setattr(robot, "snapshot", snapshot)
    monkeypatch.setattr(robot, "step_path", stalled)
    monkeypatch.setattr(robot, "step_arm_path", stopped)
    monkeypatch.setattr(robot, "hold_at", stopped)
    monkeypatch.setattr(robot, "hold_where_it_is", stopped)
    args = dict(hand="right", reference="tcp", by=[0, 0, -.01])
    if mode == "press":
        args.update(until_blocked_mm=2., press_mm=1.)
    result = ep.ex.run(ToolCall("1", "move_palm", args), ep.ctx.set_memo)
    assert events == (["path"] if mode == "fault_after_path" else ["path", "stop"])
    assert result.report["stop"] == "safety_stop" and not result.ok
    assert ep.ex.state.safety_stopped


def test_trial_example_runs_and_leaves_grading_to_reviewer(tmp_path, monkeypatch):
    from examples.integration import run_trial
    from we_harness import HARNESS_ROOT
    from we_harness.metrics import write_metrics

    task = json.loads((HARNESS_ROOT / "tasks/tasks.json").read_text())[0]
    out = tmp_path / "trial"
    provider = Scripted([("done", {"claim": "Finished."})])
    robot = ReferenceRobot()
    callbacks = []
    close = robot.close

    def close_and_record():
        callbacks.append("closed")
        close()

    def authorize(task_id, instruction):
        callbacks.append((task_id, instruction))
        return True

    monkeypatch.setattr(robot, "close", close_and_record)
    result = run_trial(robot, robot.embodiment, provider, task_id=task["id"], output=out,
                       authorize_start=authorize, repeat=2)
    assert result.outcome == "model_done"
    assert callbacks == [(task["id"], task["instruction"]), "closed"]
    assert provider.seen and task["instruction"] in str(provider.seen[0])
    assert task["overall"] not in str(provider.seen)
    label_path = out / "label.json"
    label = json.loads(label_path.read_text())
    assert label["success"] is None
    assert label["steps"] == [{"name": s, "success": None} for s in task["steps"]]
    first = json.loads((out / "metrics.json").read_text())
    assert first["run"]["mode"] == "run" and first["run"]["repeat"] == 2
    assert first["judgment"]["success"] is None
    label["success"] = False
    label_path.write_text(json.dumps(label))
    graded = write_metrics(out)
    assert graded["judgment"]["success"] is False and graded["end"]["counts_for_rates"]
