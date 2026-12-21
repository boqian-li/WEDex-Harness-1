"""Check close_hand with controlled joint feedback, independent of key touches."""
import numpy as np
import pytest

from scripts.download_assets import LOCAL
from we_harness.actions import ActionConfig, Executor
from we_harness.backends.reference import ReferenceRobot
from we_robot.kinematics import REFERENCE, URDF


@pytest.mark.skipif(not REFERENCE or URDF != LOCAL / "robot.urdf", reason="Needs public assembly")
@pytest.mark.parametrize("fingers, follow", [(0, 1.), (2, .5), (2, 0.), (1, 0.)])
def test_lateral_contact(monkeypatch, fingers, follow):
    """Inject resistance after two steps. Keep the commanded joints separate."""
    robot = ReferenceRobot()
    try:
        config = ActionConfig(trajectory="continuous", close_step_mm=4., contact_confirm_steps=3 if not fingers else 2)
        controller = Executor(robot, condition="multifinger", config=config)
        controller.decision = 1
        assert controller.set_hand_shape("right", "lateral", 50)["ok"]
        original = robot.step_hand
        previous = robot.hand_command_deg("right").copy()
        steps = 0

        def feedback(side, joints_deg, note=""):
            nonlocal steps
            steps += 1
            command = np.asarray(joints_deg, float)
            measured = command.copy()
            if steps > 2 and fingers:
                affected = slice(0, 4 * fingers)
                current = np.degrees(robot._hands()[side])
                measured[affected] = current[affected] + follow * (command - previous)[affected]
            result = original(side, measured, note)
            assert result.executed
            previous[:] = command
            robot.command[robot.fingers[side]] = np.radians(command)
            return result

        monkeypatch.setattr(robot, "step_hand", feedback)
        report = controller.close_hand("right", "lateral", -10, squeeze_mm=3.)
        assert report["ok"]
        if not fingers:
            assert "3 consecutive steps" in report["note"]
            assert not report["all_closing_fingers_stopped"]
            assert report["hold_command"] == pytest.approx(-10.)
            return
        assert report["all_closing_fingers_stopped"]
        assert report["stopped_at"] is not None and report["hold_command"] > -10.
        if fingers == 1:
            # A plateau in aperture can stop the grip even as the index still moves.
            assert report["finger_stops"]["index"].startswith("kept moving")
            assert "opening stood" in report["stop_note"]
        elif follow:
            assert "lag rule" in report["finger_stops"]["index"]
        else:
            assert "travel rule" in report["finger_stops"]["thumb"]
    finally:
        robot.close()
