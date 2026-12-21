"""In-memory backend for exercising the observation / tool / feedback loop."""
import json
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from we_harness import HARNESS_ROOT, geometry
from we_harness.types import Image
from we_robot.kinematics import Hand, REFERENCE
from we_harness.backends.base import Backend, Camera, SIDES, Snapshot, StepOutcome


class Schematic(Backend):
    name = "schematic"

    def __init__(self):
        if REFERENCE:
            raise ValueError("Unset WEDEX_URDF to use the schematic fixture")
        self.embodiment = json.loads((HARNESS_ROOT / "tests/schematic.json").read_text())
        self.table_z = 0.
        self._p = {s: np.array([x, .0, .26]) for s, x in zip(SIDES, (-.19, .19))}
        self._q = {s: np.array([1., 0., 0., 0.]) for s in SIDES}
        self._j = {s: np.zeros(20) for s in SIDES}
        self._hands = {s: Hand(s) for s in SIDES}

    def snapshot(self, with_images=True):
        cams = {}
        for name, x, z in (("ego_camera", 0, 1.12), ("wrist_left", -.19, .72), ("wrist_right", .19, .72)):
            t = np.diag([1., -1., -1., 1.])
            t[:3, 3] = [x, 0, z]
            k = np.array([[530., 0, 320], [0, 530., 240], [0, 0, 1]])
            cams[name] = Camera(name, k, np.zeros(5), 640, 480, t)

        def copy(values):
            return {k: v.copy() for k, v in values.items()}

        snap = Snapshot(time.monotonic(), copy(self._p), copy(self._q), copy(self._j), cams, [], self.table_z)
        if with_images:
            snap.images = [self._view(snap, c) for c in cams.values()]
        return snap

    @staticmethod
    def _view(snap, cam):
        def xy(p):
            return tuple(np.rint(geometry.project(cam, p)).astype(int))

        frame = np.full((480, 640, 3), (244, 245, 242), dtype=np.uint8)
        for x in np.arange(-.5, .51, .05):
            cv2.line(frame, xy([x, -.4, 0]), xy([x, .4, 0]), (223, 224, 221))
            cv2.line(frame, xy([-.5, x, 0]), xy([.5, x, 0]), (223, 224, 221))
        cv2.circle(frame, xy([0, .05, .025]), 13, (65, 102, 225), -1, cv2.LINE_AA)
        for side, color in zip(SIDES, ((163, 97, 34), (89, 122, 29))):
            palm = xy(snap.tcp_p[side])
            cv2.circle(frame, palm, 12, color, -1, cv2.LINE_AA)
            for tip in geometry.hand_points(snap, side).values():
                cv2.line(frame, palm, xy(tip), color, 3, cv2.LINE_AA)
                cv2.circle(frame, xy(tip), 5, color, -1, cv2.LINE_AA)
        cv2.putText(frame, "WEDex  /  offline    " + cam.name, (20, 38), cv2.FONT_HERSHEY_SIMPLEX,
                    .65, (58, 55, 51), 2, cv2.LINE_AA)
        return Image(cam.name, cv2.imencode(".jpg", frame)[1].tobytes(), 640, 480)

    def step_arm(self, side, dp, rot_deg, note=""):
        return self.step_arm_hand(side, dp, rot_deg, self._j.get(side), note)

    def step_hand(self, side, joints_deg, note=""):
        return self.step_arm_hand(side, np.zeros(3), np.zeros(3), joints_deg, note)

    def step_arm_hand(self, side, dp, rot_deg, joints_deg, note=""):
        if side not in SIDES:
            return StepOutcome(False, "unknown side")
        dp, rot, joints = (np.asarray(v, float) for v in (dp, rot_deg, joints_deg))
        for a, n in ((dp, 3), (rot, 3), (joints, 20)):
            if a.shape != (n,) or not np.isfinite(a).all():
                return StepOutcome(False, "invalid command")
        if np.linalg.norm(dp) > self.max_step_m + 1e-9 or np.linalg.norm(rot) > self.max_step_deg + 1e-9:
            return StepOutcome(False, "step limit")
        hand = self._hands[side]
        if np.any(np.radians(joints) < hand.lower) or np.any(np.radians(joints) > hand.upper):
            return StepOutcome(False, "joint limit")
        box = self.embodiment["arms"]["workspace_box_m"]
        p = self._p[side] + dp
        if np.any(p < box["min"]) or np.any(p > box["max"]):
            return StepOutcome(False, "workspace")
        snap = self.snapshot(False)
        other = "right" if side == "left" else "left"

        def points(s):
            return np.array([snap.tcp_p[s], *geometry.hand_points(snap, s).values()])

        fixed = points(other)
        r0 = Rotation.from_quat(np.roll(self._q[side], -1))
        for a in np.linspace(0., 1., 11):
            snap.tcp_p[side] = self._p[side] + a * dp
            r = Rotation.from_rotvec(np.radians(rot) * a) * r0
            snap.tcp_q[side] = np.roll(r.as_quat(), 1)
            snap.hand_deg[side] = self._j[side] + a * (joints - self._j[side])
            moving = points(side)
            if any(z < self.table_at(x, y) for x, y, z in moving):
                return StepOutcome(False, "table")
            if np.min(np.linalg.norm(moving[:, None] - fixed, axis=-1)) < self.embodiment["rules"]["hands_min_gap_m"]:
                return StepOutcome(False, "inter-hand distance")
        self._p[side], self._q[side], self._j[side] = p, snap.tcp_q[side], joints.copy()
        return StepOutcome(True)
