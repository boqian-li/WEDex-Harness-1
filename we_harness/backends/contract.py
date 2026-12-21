"""Validate adapter inputs at startup and during an episode. Hardware interlocks stay in the driver."""
from typing import Protocol

import numpy as np

from .base import Backend, SIDES, Snapshot, StepOutcome


class JointPaths(Protocol):
    """Optional extensions for coordinated, continuous arm paths."""
    step_mode: str  # "joint"
    kin: object
    body: object

    def arm_now(self) -> np.ndarray: ...
    def arm_joints(self, side: str) -> np.ndarray: ...
    def arm_command_now(self, side: str): ...
    def hand_command_deg(self, side: str): ...
    def arm_joint_limits_deg(self, side: str): ...
    def wrist_envelope(self): ...
    def ik_rest(self, side: str): ...
    def tcp_from_joints(self, side: str, q7): ...
    def tcp_of(self, side: str, q14): ...
    def arm_path_to(self, side: str, dps, rvs_deg, q14=None, limit=64): ...
    def check_path(self, rows) -> str: ...
    def check_arm_path(self, side: str, qs, q14=None) -> str: ...
    def hand_path_problems(self, side: str, waypoints_deg) -> str: ...
    def hold_at(self, side: str, q7_rad, offset=None, note="") -> StepOutcome: ...
    def press_after_stop(self, side: str, offset=None): ...
    def step_arm_joints(self, side: str, q7_rad, joints_deg=None, note="") -> StepOutcome: ...
    def step_arm_path(self, side: str, qs, note="") -> StepOutcome: ...
    def step_path(self, arm_paths: dict, hand_paths=None, note="", offsets=None) -> StepOutcome: ...
    def step_hands(self, targets: dict, note="") -> StepOutcome: ...


def _finite(value, shape, field):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {field} of shape {shape}")
    return a


def validate_snapshot(s: Snapshot, *, with_images=True):
    if s.faults:
        raise ValueError("Robot reports faults")
    _finite([s.t, s.table_z], (2,), "time and table height")
    for side in SIDES:
        _finite(s.tcp_p[side], (3,), "TCP position")
        q = _finite(s.tcp_q[side], (4,), "TCP orientation")
        if abs(np.linalg.norm(q) - 1.) > 1e-4:
            raise ValueError("Expected a unit quaternion")
        _finite(s.hand_deg[side], (20,), "hand angles")
    if not with_images:
        return
    expected = {"ego_camera", "wrist_left", "wrist_right"}
    if {i.camera for i in s.images} != expected or len(s.images) != 3:
        raise ValueError("Expected one head and two wrist images")
    for image in s.images:
        cam = s.cameras[image.camera]
        k = _finite(cam.K, (3, 3), "camera matrix")
        t = _finite(cam.T_world_optical, (4, 4), "camera transform")
        r = t[:3, :3]
        if (cam.name != image.camera or not image.jpeg or min(cam.width, cam.height, k[0, 0], k[1, 1]) <= 0
                or not np.isfinite(cam.distortion).all() or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(r), 1.) or not np.allclose(t[3], [0, 0, 0, 1])):
            raise ValueError(f"Invalid camera {image.camera}")


def check_cameras(snap, depth=None):
    """Check RGB frames before a model request and depth coverage at startup."""
    import cv2
    for image in snap.images:
        cam = snap.cameras[image.camera]
        frame = cv2.imdecode(np.frombuffer(image.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if len(image.jpeg) < 1000 or frame is None or frame.shape[:2] != (cam.height,cam.width):
            raise ValueError(f"Invalid image from {cam.name}")
    if depth is not None:
        source = depth()
        values = np.asarray(source.depth(), dtype=float) if source is not None else np.empty(0)
        if values.ndim != 2 or not values.size or (np.isfinite(values) & (values > 0)).mean() < .30:
            raise ValueError("Head depth coverage is below 30%")


def validate_backend(backend: Backend, embodiment: dict, *, require_depth=False):
    env = backend.envelope or {}
    bounds = _finite([env.get("box_min"), env.get("box_max")], (2, 3), "workspace")
    box = embodiment["arms"]["workspace_box_m"]
    if np.any(bounds[0] >= bounds[1]) or not np.allclose(bounds, [box["min"], box["max"]]):
        raise ValueError("Invalid workspace or mismatch between envelope and embodiment")
    _finite([env.get("tip_floor_m"), env.get("housing_floor_m")], (2,), "floor limits")
    steps = _finite([backend.max_step_m, backend.max_step_deg], (2,), "step limits")
    if min(steps) <= 0:
        raise ValueError("Invalid step limits")
    if getattr(backend, "step_mode", "") == "joint":
        for name, fn in vars(JointPaths).items():
            if not name.startswith("_") and callable(fn) and not callable(getattr(backend, name, None)):
                raise ValueError(f"Missing joint mode method {name}")
        for field in ("kin", "body"):
            if getattr(backend, field, None) is None:
                raise ValueError(f"Missing joint mode attribute {field}")
    snap = backend.snapshot()
    validate_snapshot(snap)
    if require_depth and not callable(getattr(backend, "ego_depth", None)):
        raise ValueError("Depth tools require a head depth source")
    check_cameras(snap, backend.ego_depth if require_depth else None)
    if not np.isclose(snap.table_z, embodiment["table_z_m"], atol=1e-6, rtol=0):
        raise ValueError("Snapshot and embodiment disagree on table height")
    for side in SIDES:
        if np.any(snap.tcp_p[side] < bounds[0]) or np.any(snap.tcp_p[side] > bounds[1]):
            raise ValueError(f"{side} TCP outside workspace")
