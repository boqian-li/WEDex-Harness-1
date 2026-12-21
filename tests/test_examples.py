import base64
import json

import numpy as np
import pytest
from scripts.check_reference import frozen_table
from scripts.assets import verify
from we_harness import preflight
from we_harness.backends.contract import validate_snapshot
from we_harness.backends.reference import ReferenceRobot
from we_harness.providers.scripted import Scripted
from we_harness.types import ContinuationError
from we_robot.kinematics import REFERENCE, URDF
from scripts.download_assets import LOCAL

assembled = pytest.mark.skipif(not REFERENCE or URDF != LOCAL / "robot.urdf", reason="Needs public assembly")


def test_frozen_results():
    poses = frozen_table()
    assert len(poses) == 18 and sum(len(e[s]) for e in poses.values() for s in ("left","right")) == 524
    assert all("design" not in p and "relabel_dropped" not in p for p in poses.values())


def test_reference_identity_required(tmp_path):
    path = tmp_path / "robot.urdf"
    path.write_text("<robot/>")
    with pytest.raises(SystemExit, match="missing or different"):
        verify(path)


def test_preflight():
    report = preflight.run()
    assert report["ok"] and report["mode"] == "scripted"
    assert report["requests"] == 4 and report["segments"] == 2
    assert list(report["checks"]) == ["images", "tool_result", "continuation", "rotation"]


def test_synthetic_multi_turn(monkeypatch):
    monkeypatch.setattr(preflight.secrets, "choice", lambda _: "7")
    monkeypatch.setattr(preflight.secrets, "randbelow", lambda _: 333)
    class Inspector(Scripted):
        def complete(self, system, tools, messages, segment):
            assert len(tools) == 15
            parts = messages[-1]["parts"]
            if self.i == 0:
                assert len([p for p in parts if p["type"] == "image" and p["jpeg"]]) == 3
                assert "777" not in str([p["text"] for p in parts if p["type"] == "text"])
            elif self.i == 3:
                assert segment == 1 and len(messages) == 1
                assert "Receipt number 1333" in parts[0]["text"]
            else:
                assert messages[-2]["role"] == "assistant"
                assert parts[0]["type"] == "tool_result"
                assert parts[0]["call_id"] == messages[-2]["tool_calls"][0].id
            return super().complete(system, tools, messages, segment)

    probe = Inspector([("note", {"text": v}) for v in ("777", "1333", "777")] + [("done", {"claim": "1333"})])
    assert preflight.run(probe)["ok"]


def test_preflight_safety_and_error_reporting():
    for step in [("move_palm", {}), ("note", {"text": "wrong"}), ("note", {})]:
        result = preflight.run(Scripted([step]))
        assert result["failed"] == "images" and not result["ok"] and result["requests"] == 1

    def fail(_):
        raise ContinuationError("must stay private")
    result = preflight.run(Scripted(fail))
    assert result["error"] == "ContinuationError" and "private" not in json.dumps(result)


def test_api_adapters_build_synthetic_image_requests_without_credentials():
    from we_harness.providers.base import Provider
    from we_harness.providers.anthropic_messages import AnthropicMessages
    from we_harness.providers.gemini_vertex import GeminiVertex
    from we_harness.providers.openai_responses import OpenAIResponses
    from we_harness.context import EpisodeContext
    from we_harness.types import Observation
    from we_harness.tools import toolset
    ctx = EpisodeContext("Read the digits.")
    imgs = [preflight._digit(str(i), i) for i in "456"]
    ctx.begin(Observation(1, imgs, "Read the cards.", {}))
    for cls in (AnthropicMessages, GeminiVertex, OpenAIResponses):
        obj = object.__new__(cls)
        Provider.__init__(obj, "test", "high")
        data = obj.request("Read cards", toolset("multifinger"), ctx.messages())
        payload = json.dumps(data)
        for img in imgs:
            assert base64.b64encode(img.jpeg).decode() in payload
        assert "note" in payload and "done" in payload


@assembled
def test_public_robot_frames_and_limits():
    from we_harness.actions import Executor
    from we_harness.types import ToolCall
    from we_harness.geometry import hand_points
    b = ReferenceRobot()
    validate_snapshot(b.snapshot())
    q = b.d.qpos.copy()
    assert not b.step_arm_hand("right", [0]*3, [0]*3, [np.nan]*20).executed
    assert not b.step_arm("left", [.15,0,0], [0]*3).executed
    assert not b.step_hand("right", [200]*20).executed
    np.testing.assert_array_equal(q, b.d.qpos)
    ex = Executor(b, condition="multifinger")
    for side in ("left", "right"):
        cmd = ToolCall("p", "set_hand_shape", dict(hand=side, posture="point", value=0, dry_run=False))
        result = ex.run(cmd, lambda _: None)
        assert result.ok
        tip = hand_points(b.snapshot(False), side)["index_finger"]
        np.testing.assert_allclose(tip, b.d.body(side[0]+"_index_finger_tip").xpos, atol=1e-7)
        np.testing.assert_allclose(result.report["reference_end"], tip, atol=.001)
    b.close()


def test_portable_preset_contract(monkeypatch):
    from we_harness import HARNESS_ROOT, providers
    from we_harness.providers import anthropic_messages
    from we_harness.providers.base import Provider, request_limits

    class Offline(Provider):
        def complete(self, *args, **kwargs):
            raise AssertionError("No model calls expected")

    models = [json.loads(f.read_text()) for f in (HARNESS_ROOT / "configs/models").glob("*.json")]
    assert len(models) == 18
    assert len([c for c in models if c["effort"] == "high"]) == 7
    for c in models:
        assert set(c) == {"model", "provider", "timeout_s", "max_output_tokens", "effort"}
        limit = 65536 if c["provider"] == "gemini" else 64000 if c["effort"] in ("xhigh","max") else 32000
        fable = c["model"] == "claude-fable-5-2"
        timeout = 540 if fable or c["provider"] == "gemini" else 300
        if c["effort"] in ("xhigh", "max"):
            timeout = 1500 if fable else 900
        assert (c["max_output_tokens"], c["timeout_s"]) == (limit, timeout)
        client = Offline(c["model"], c["effort"])
        assert (client.max_output_tokens, client.timeout_s) == (limit, timeout)
        if c["effort"] == "high":
            assert request_limits(c["model"], None) == (limit, timeout)
    cfg = next(m for m in models if m["model"] == "claude-fable-5-2" and m["effort"] == "high")
    monkeypatch.setattr(anthropic_messages, "AnthropicMessages", lambda *args, **kw: (args, kw))
    assert providers.make(cfg)[1]["platform"] == "anthropic"
    with pytest.raises(ValueError):
        providers.make(cfg, deployment={"max_output_tokens": 4})
    with pytest.raises(ValueError):
        providers.make(cfg, deployment={"platform": "bedrock"})
    local = dict(platform="bedrock", region="example-region", model_id="example-profile")
    args, kw = providers.make(cfg, deployment=local)
    assert args == ("example-profile", "high") and kw["max_output_tokens"] == 32000
    assert "region" not in cfg
    partial = {"provider": cfg["provider"], "model": cfg["model"], "timeout_s": 42}
    _, kw = providers.make(partial, deployment=local)
    assert (kw["max_output_tokens"], kw["timeout_s"]) == (32000, 42)


def test_scrub():
    from we_harness.evidence import _scrub
    data = {"messages": [{"X-Goog-Api-Key": "secret", "endpoint": "private", "max_output_tokens": 64000}]}
    assert _scrub(data)["messages"][0] == {"X-Goog-Api-Key": "<redacted>", "endpoint": "<redacted>",
                                           "max_output_tokens": 64000}


def test_asset_integrity(tmp_path):
    from scripts.download_assets import verify as verify_public
    (tmp_path / "LICENSE").write_text("incomplete")
    with pytest.raises(ValueError, match="Missing or modified"):
        verify_public(tmp_path, "arms")


@pytest.mark.parametrize("case,error", [("unknown", ValueError), ("declined", PermissionError),
                                        ("existing", FileExistsError), ("fault", RuntimeError)])
def test_trial_example_closes_on_failure(tmp_path, case, error, monkeypatch):
    from unittest.mock import Mock
    from examples import integration

    backend = Mock()
    provider = Mock()
    build = Mock(side_effect=RuntimeError("Observation unavailable"))
    monkeypatch.setattr(integration, "build_episode", build)
    authorize = Mock(return_value=case == "fault")
    out = tmp_path if case == "existing" else tmp_path / "trial"
    with pytest.raises(error):
        integration.run_trial(backend, {}, provider, output=out, authorize_start=authorize,
                              task_id="unknown" if case == "unknown" else "T01")
    assert authorize.call_count == int(case in {"declined", "fault"})
    assert build.call_count == int(case == "fault")
    backend.close.assert_called_once_with()
    provider.complete.assert_not_called()
    assert not (out / "label.json").exists()
