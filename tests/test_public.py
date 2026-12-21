import json
from pathlib import Path

import numpy as np
import pytest

from we_harness import geometry as g
from we_harness.ablation import tools_for
from we_harness.backends.contract import validate_backend, validate_snapshot
from .schematic import Schematic
from we_harness.tools import toolset
from we_robot.hands.collision import checker
from we_robot.hands.library import PostureLibrary
from we_robot.kinematics import REFERENCE

offline = pytest.mark.skipif(REFERENCE, reason="Run without WEDEX_URDF for schematic mode")
root = Path(__file__).resolve().parents[1]


def test_tasks():
    tasks = json.loads((root / "tasks/tasks.json").read_text())
    assert [t["id"] for t in tasks] == [f"T{i:02}" for i in range(1, 34)]
    assert sum(t["core"] for t in tasks) == 19
    assert all(t["image"] == f"images/{t['id']}.jpg" for t in tasks)
    assert all(t["instruction_zh"] and (root / "tasks" / t["image"]).is_file() for t in tasks)
    assert next(t["instruction"] for t in tasks if t["id"] == "T13") == "Put both coins into the bank through its slot."
    assert all(t["instruction"] and t["overall"] and len(t["steps"]) == len(t["steps_zh"]) > 0 for t in tasks)


def test_postures():
    library = PostureLibrary.load()
    assert len(library.names()) == 17 and library.hidden == {"pinch_pad"}
    for name in library.names(include_hidden=True):
        if name not in library.hidden:
            assert (root / f"prompts/posture_sheets/posture_{name}.jpg").is_file()
        for side in ("left", "right"):
            limits = library.get(name, hidden_ok=True).range(side)
            for v in limits or [None]:
                q = library.joints_deg(side, name, v)
                assert q.shape == (20,) and np.isfinite(q).all()


@pytest.mark.parametrize("ablation,count", [(None,15), ("no_postures",12), ("no_depth",13), ("no_calibration",12)])
def test_ablation(ablation, count):
    names = {t["name"] for t in tools_for(toolset("multifinger"), ablation)}
    assert len(names) == count
    assert ("set_hand_shape" in names) == (ablation != "no_postures")
    assert ("measure_object" in names) == (ablation not in ("no_depth", "no_calibration"))
    assert ("locate" in names) == (ablation != "no_calibration")


def test_depth_ablation_keeps_arm_feedback_in_older_hardware_profiles():
    from we_harness.ablation import embodiment_for

    tracking = "The arm can drift"
    fact = f"From a located point to a fingertip moved there, the offset varied (head depth). {tracking}"
    setup = {"hands": {"measured": [fact]}, "cameras": {}}
    for ablation in ("no_depth", "no_calibration"):
        assert embodiment_for(setup, ablation)["hands"]["measured"] == [tracking]
    assert setup["hands"]["measured"] == [fact]


@offline
def test_projection():
    s = Schematic().snapshot()
    validate_snapshot(s)
    x = np.array([.04, .07, .09])
    cams = list(s.cameras.values())
    cams[0].distortion[0] = .08
    pixels = [g.project(cam, x) for cam in cams]
    out = g.triangulate(cams, pixels)
    assert out["ok"] and np.allclose(out["xyz"], x, atol=1e-7)
    plane = g.pixel_on_plane(cams[0], pixels[0], x, [0, 0, 1])
    assert plane["ok"] and np.allclose(plane["xyz"], x)
    s.cameras["ego_camera"].T_world_optical[0, 0] *= -1
    with pytest.raises(ValueError):
        validate_snapshot(s)


@offline
def test_contract():
    b = Schematic()
    with pytest.raises(ValueError):
        validate_backend(b, b.embodiment)
    b.envelope = dict(box_min=[-.44,-.32,.08], box_max=[.44,.32,.6], tip_floor_m=0, housing_floor_m=0)
    validate_backend(b, b.embodiment)
    b.step_mode = "joint"
    with pytest.raises(ValueError, match="Missing joint mode"):
        validate_backend(b, b.embodiment)


@offline
def test_refusals_are_atomic():
    b = Schematic()
    before = b.snapshot(False)
    for dp, r, q in (([0, 0, .1], [0]*3, [0]*20), ([0, 0, .01], [0]*3, [150]*20),
                     ([0, 0, .01], [0]*3, [np.nan]*20), ([0]*3, [11]*3, [0]*20)):
        assert not b.step_arm_hand("right", dp, r, q).executed
    after = b.snapshot(False)
    for k in ("tcp_p", "tcp_q", "hand_deg"):
        np.testing.assert_equal(getattr(before, k), getattr(after, k))
    for _ in range(15):
        out = b.step_arm("right", [0, 0, -.02], [0]*3)
        if not out.executed:
            break
    assert out.refusal == "table"
    b = Schematic()
    for _ in range(15):
        out = b.step_arm("right", [-.03, 0, 0], [0]*3)
        if not out.executed:
            break
    assert out.refusal == "inter-hand distance"


def test_finger_clearance():
    col = checker("right")
    q = np.zeros(20)
    gap, pair = col.clearance(q)
    assert np.isfinite(gap) and gap == pytest.approx(col.pair_clearance(q, *pair))
    assert col.path_clearance(q, q, 2, [pair, ("thumb", "*")])[0] >= gap
    with pytest.raises(ValueError):
        col.clearance(np.full(20, np.nan))


@pytest.mark.skipif(not REFERENCE, reason="Requires locally supplied assembly")
def test_fk_against_mujoco():
    from we_robot.body import shared
    from we_robot.kinematics import ArmFK, HandPoints, FLANGE_TO_TCP
    from scipy.spatial.transform import Rotation
    arm, points, body = ArmFK(), HandPoints(), shared()
    rng = np.random.default_rng(136)
    for side in ("left", "right"):
        for _ in range(5):
            q = rng.uniform(-.35, .35, 7)
            fingers = rng.uniform(-.1, .4, 20)
            body._set({side:q}, {side:fingers})
            flange = body.d.body(arm.arm_link(side))
            pose = arm.tcp(side, q)
            R = Rotation.from_quat(np.roll(pose.q, -1)).as_matrix()
            np.testing.assert_allclose(R, flange.xmat.reshape(3, 3), atol=1e-7)
            np.testing.assert_allclose(pose.p, flange.xpos + R @ FLANGE_TO_TCP, atol=1e-7)
            for name, p in points.points(side, pose, fingers).items():
                np.testing.assert_allclose(p, body.d.body(f"{side[0]}_{name}_tip").xpos, atol=1e-7)


@pytest.mark.skipif(not REFERENCE, reason="Requires locally supplied assembly")
def test_external_observation_only(tmp_path):
    from examples.integration import observe_only
    from we_harness.backends import Backend, Camera, Snapshot
    import cv2

    class Fixture(Backend):
        name = "read-only"
        envelope = dict(box_min=[-.44,-.32,.08], box_max=[.44,.32,.6], tip_floor_m=0, housing_floor_m=0)
        table_z = 0.

        def snapshot(self, with_images=True):
            from we_harness.types import Image
            jpeg = cv2.imencode(".jpg", np.zeros((480, 640, 3), np.uint8))[1].tobytes()
            k = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1.]])
            cameras = {}
            for name, x in zip(("ego_camera", "wrist_left", "wrist_right"), (0., -.16, .16)):
                t = np.diag([1., -1., -1., 1.])
                t[:3, 3] = [x, 0, .8]
                cameras[name] = Camera(name, k, np.zeros(5), 640, 480, t)
            p = {"left": np.array([-.16, 0., .31]), "right": np.array([.16, 0., .31])}
            return Snapshot(1., p, {s:np.array([1., 0., 0., 0.]) for s in p}, {s:np.zeros(20) for s in p},
                            cameras, [Image(n, jpeg, 640, 480) for n in cameras] if with_images else [], 0.)

        def step_arm(self, *args, **kwargs):
            raise AssertionError("Observation check attempted motion")

        step_hand = step_arm_hand = step_arm

    out = tmp_path / "run"
    result = observe_only(Fixture(), json.loads((root / "tests/schematic.json").read_text()), out)
    assert result.outcome == "gave_up", result.reason
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["run"]["task_id"] == "T01"
    assert metrics["run"]["mode"] == "observation" and not metrics["end"]["counts_for_rates"]


@offline
def test_tcp_probe():
    from we_harness.actions import Executor
    from we_harness.types import ToolCall
    from we_harness.backends.base import StepOutcome
    b = Schematic()
    ex = Executor(b, condition="multifinger")

    def probe(**options):
        args = dict(hand="right", reference="tcp", by=[0,0,-.01], until_blocked_mm=2.)
        return ex.run(ToolCall("t", "move_palm", {**args, **options}), lambda _: None)

    z0 = b.snapshot(False).tcp_p["right"][2]
    assert not probe().ok
    b.supports_probe = True
    assert not probe(press_mm=1).ok
    assert not probe(rotate_deg=[1,0,0]).ok
    assert not probe(until_blocked_mm=.1).ok
    assert b.snapshot(False).tcp_p["right"][2] == z0
    result = probe()
    assert result.ok and result.report["steps"] == "5/5"
    assert result.report["step_log_mm"] == [[2.,2.]]*5
    assert b.snapshot(False).tcp_p["right"][2] == pytest.approx(z0-.010)
    b.step_arm = lambda *args, **kwargs: StepOutcome(True)
    result = probe()
    assert result.ok and result.report["contact_step"] == 1 and result.report["steps"] == "2/5"
    b.step_arm = lambda *args, **kwargs: StepOutcome(False, "limit")
    assert probe().report["stop"] == "refused"
    b.step_arm = lambda *args, **kwargs: StepOutcome(False, "fault", True)
    assert probe().report["stop"] == "safety_stop"


@offline
def test_camera_startup():
    from types import SimpleNamespace
    from we_harness.backends.contract import check_cameras
    snap = Schematic().snapshot()
    z = np.zeros((10,10))
    z[:3] = 1.
    source = SimpleNamespace(depth=lambda: z)
    check_cameras(snap, lambda: source)
    z[0,0] = np.nan
    with pytest.raises(ValueError, match="depth coverage"):
        check_cameras(snap, lambda: source)
    snap.images[0].jpeg = b"corrupt"
    with pytest.raises(ValueError, match="Invalid image"):
        check_cameras(snap)


@pytest.mark.skipif(not REFERENCE, reason="Requires locally supplied assembly")
@pytest.mark.parametrize("side", ["left", "right"])
def test_hand_structural_pairs_and_palm(side):
    col = checker(side)
    q = np.zeros(20)
    raw = col.pair_clearance(q, "pinky", "ring_finger")
    assert raw < col.clearance(q)[0] < .006
    # Synthetic fold for collision geometry only. Never send this to hardware.
    q[:4] = np.radians([90, 0, 105, 75])
    gap, pair = col.clearance(q, ("thumb", "*"))
    assert gap < 0 and "wrist" in pair and any(p.startswith("thumb_") for p in pair)
    assert col.clearance(q, [("thumb", "*"), ("thumb", "palm")])[0] > gap
    for _, links in col._contacts(q):
        if "wrist" in links:
            assert not any("proximal" in link for link in links)


def test_contact_exceptions_are_pair_specific(monkeypatch):
    from we_robot.hands.collision import HandCollision

    col = HandCollision.__new__(HandCollision)
    contacts = [(.0022, ("pinky_proximal", "ring_finger_proximal")),
                (.003, ("pinky_middle", "ring_finger_middle")),
                (.004, ("thumb_tip", "wrist"))]
    monkeypatch.setattr(col, "_contacts", lambda _: contacts)
    assert col.clearance(None) == contacts[1]
    assert col.clearance(None, ("ring_finger", "pinky")) == contacts[2]
    assert col.clearance(None, [("pinky", "*"), ("thumb", "*")]) == contacts[2]


@pytest.mark.parametrize("vendor", ["openai", "anthropic", "gemini"])
@pytest.mark.parametrize("status", [400, 401, 429, None])
def test_provider_error_privacy(vendor, status):
    from types import SimpleNamespace
    from we_harness.providers.anthropic_messages import AnthropicMessages
    from we_harness.providers.openai_responses import OpenAIResponses
    from we_harness.providers.gemini import Gemini
    from we_harness.types import ContinuationError, FatalProviderError, RetryableError

    private = "private-placeholder"
    message = "reasoning signature " + private
    sdk = SimpleNamespace(**{name: type(name, (Exception,), {}) for name in
                             ("APIConnectionError", "APITimeoutError", "RateLimitError",
                              "InternalServerError", "BadRequestError", "APIStatusError")})

    def request(*args, **kwargs):
        if vendor == "gemini" and status:
            return SimpleNamespace(status_code=status, text=message)
        errors = {400: sdk.BadRequestError, 401: sdk.APIStatusError, 429: sdk.RateLimitError,
                  None: sdk.APIConnectionError}
        exc = errors[status](message)
        exc.status_code = status
        raise exc

    cls = {"openai": OpenAIResponses, "anthropic": AnthropicMessages, "gemini": Gemini}[vendor]
    client = cls.__new__(cls)
    client._openai = client._anthropic = sdk
    client.evidence = None
    client._model_id = None
    client.request = lambda *_: {}
    client.client = SimpleNamespace(messages=SimpleNamespace(create=request), responses=SimpleNamespace(create=request))
    client._requests = SimpleNamespace(post=request)
    client._api_key, client.url, client.timeout_s = private, private, 1
    kind = {400: ContinuationError, 401: FatalProviderError, 429: RetryableError, None: RetryableError}[status]
    with pytest.raises(kind) as caught:
        if vendor == "gemini":
            client._post({})
        else:
            client.complete("", [], [], 1)
    assert private not in str(caught.value)
    assert caught.value.__context__ is None or caught.value.__suppress_context__
    if status:
        assert str(status) in str(caught.value)
