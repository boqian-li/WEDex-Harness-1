"""Load a site's measurements offline. This example has no actuator or network client."""
import json
from pathlib import Path

import numpy as np

from we_harness.backends.base import Camera


def array(data, key, shape):
    x = np.asarray(data[key])
    if x.shape != shape or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        expected = f"a finite array of shape {shape}" if shape else "a finite number"
        raise ValueError(f"Fill in {key} with {expected}")
    return x.astype(float)


def positive(data, key):
    x = array(data, key, ()).item()
    if x <= 0:
        raise ValueError(f"{key} must be positive")
    return x


def rotation(r):
    if not (np.allclose(r.T @ r, np.eye(3), atol=1e-5) and np.isclose(np.linalg.det(r), 1.)):
        raise ValueError("Expected a proper rotation matrix")


def transform(data, key):
    t = array(data, key, (4, 4))
    rotation(t[:3, :3])
    if not np.allclose(t[3], [0, 0, 0, 1]):
        raise ValueError(f"Check the last row of {key}")
    return t


def intrinsics(view):
    for key in ("width", "height"):
        if type(view[key]) is not int or view[key] <= 0:
            raise ValueError(f"Invalid image {key}")
    k = array(view, "K", (3, 3))
    if (min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1])
            or not np.allclose([k[0, 1], k[1, 0]], 0)):
        raise ValueError("Check focal lengths and the last row of K")
    return k


def camera(name, view, world_flange=None):
    """Call for each image, with the flange pose measured at its exposure."""
    k = intrinsics(view)
    dist = array(view, "distortion", (5,))
    if name == "ego_camera":
        pose = transform(view, "T_world_optical")
    else:
        pose = transform({"flange": world_flange}, "flange") @ transform(view, "T_flange_optical")
    return Camera(name, k, dist, view["width"], view["height"], pose)


SIDES = ("left", "right")
VIEWS = ("ego_camera", "wrist_left", "wrist_right")


def read(directory, name):
    return json.loads((Path(directory) / (name + ".json")).read_text())


def plane(env):
    p = env["table_plane"]
    if p is None:
        return (0., 0., float(env["table_z"]))
    if set(p) != {"slope_x", "slope_y", "z0"}:
        raise ValueError("Expected slope_x, slope_y and z0")
    result = tuple(array(p, key, ()).item() for key in ("slope_x", "slope_y", "z0"))
    if max(map(abs, result[:2])) > .05:
        raise ValueError("Check the table slope")
    return result


def check_limits(env, backend):
    positive_limits = ("min_hand_gap_m", "max_tcp_speed_m_s", "max_rot_speed_deg_s",
                       "max_finger_speed_deg_s", "max_start_jump_m", "max_finger_start_jump_deg",
                       "max_track_lag_m", "max_finger_track_lag_deg")
    floors = ("table_z", "tip_floor_m", "tcp_floor_m", "housing_floor_m")
    if set(env) != {*positive_limits, *floors, "box_min", "box_max", "table_plane"}:
        raise ValueError("Check envelope fields against the template")
    for key in positive_limits:
        positive(env, key)
    for key in floors:
        array(env, key, ())
    lo, hi = (array(env, k, (3,)) for k in ("box_min", "box_max"))
    if np.any(lo >= hi) or lo[2] < env["table_z"]:
        raise ValueError("Invalid workspace or lower bound below table_z")
    plane(env)
    for key in ("max_step_m", "max_step_deg", "speed_m_s", "hand_speed_deg_s"):
        positive(backend, key)
    if backend["speed_m_s"] > env["max_tcp_speed_m_s"] or backend["hand_speed_deg_s"] > env["max_finger_speed_deg_s"]:
        raise ValueError("Requested speed exceeds envelope")
    for key in ("body_floor_m", "min_arms_gap_m", "min_hand_cross_gap_m", "hand_surface_pad_m",
                "min_self_gap_m", "min_finger_clearance_m"):
        if array(backend, key, ()).item() < 0:
            raise ValueError(f"Negative clearance in {key}")
    if backend["step_mode"] not in ("tcp", "joint") or type(backend["refuse_finger_contact"]) is not bool:
        raise ValueError("Check step mode and finger contact policy")
    if backend["step_mode"] == "joint":
        positive(backend, "joint_speed_deg_s")
    joints = backend["passive_hand_joints"]
    if set(joints) != set(SIDES):
        raise ValueError("Specify passive joints by side")
    for indices in joints.values():
        if not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < 20 for i in indices) or len(set(indices)) != len(indices):
            raise ValueError("Expected unique passive joint indices from 0 to 19")


def depth_transform(d):
    intrinsics(d)
    if type(d["fps"]) is not int or d["fps"] <= 0:
        raise ValueError("Expected a positive depth frame rate")
    positive(d, "depth_scale_m")
    if not isinstance(d["model"], str) or not d["model"].strip() or np.any(array(d, "distortion", (5,)) != 0):
        raise ValueError("Supply rectified pinhole depth with matching intrinsics")
    t = np.eye(4)
    t[:3, :3] = array(d["depth_to_color"], "rotation", (9,)).reshape(3, 3).T
    rotation(t[:3, :3])
    t[:3, 3] = array(d["depth_to_color"], "translation", (3,))
    return t


def load(directory, *, depth=True):
    robot, env, views = (read(directory, key) for key in ("robot", "envelope", "cameras"))
    check_limits(env, read(directory, "backend"))
    robot["rules"]["max_tcp_speed_m_s"] = env["max_tcp_speed_m_s"]
    if not isinstance(robot["rules"]["note"], str) or not robot["rules"]["note"].strip():
        raise ValueError("Describe the installed robot in rules.note")
    from we_robot.planning import validate_planning
    validate_planning(robot["arms"]["planning"])
    limits = robot["arms"]["joint_limits_deg"]
    margin = array(limits, "planning_margin_deg", (7,))
    elbow = array(limits, "elbow_j4_max_deg", ()).item()
    for side in SIDES:
        lower = array(limits[side], "lower", (7,)) + margin
        upper = array(limits[side], "upper", (7,)) - margin
        upper[3] = min(upper[3], elbow)
        if np.any(margin < 0) or np.any(upper <= lower):
            raise ValueError("Invalid arm limits or planning margins")
    wrist = robot["arms"]["wrist_envelope_deg"]
    bp = array(wrist, "breakpoints", (len(wrist["breakpoints"]), 2))
    pad = array(wrist, "planning_margin_deg", ()).item()
    if (len(bp) < 2 or bp[0, 0] != 0 or np.any(np.diff(bp[:, 0]) <= 0) or
            np.any(np.diff(bp[:, 1]) > 0) or pad < 0 or np.any(bp[:, 1] <= pad)):
        raise ValueError("Invalid wrist envelope")
    robot["cameras"] = {}
    for name in VIEWS:
        positive(views[name], "fps")
        v = camera(name, views[name], np.eye(4))
        kind = "fixed head camera" if name == "ego_camera" else "wrist camera"
        robot["cameras"][name] = f"{v.width}x{v.height} {kind}"
    if depth:
        d = read(directory, "ego_depth")
        depth_transform(d)
        positive(d, "depth_correction_scale")
    return robot, env, views


def calibrated_geometry(directory, env):
    """Build FK and clearance from the same measured angles, in a fresh hardware process."""
    from we_robot.body import BodyClearance, GravitySag
    from we_robot.kinematics import ArmFK, REFERENCE, URDF

    if not REFERENCE or URDF != (Path(directory) / "robot.urdf").resolve():
        raise ValueError("Set WEDEX_URDF to the fitted robot.urdf before starting Python")
    doc = read(directory, "correction")
    body, kin = BodyClearance(), ArmFK()
    compliance = {}
    for side in SIDES:
        base, delta, compliance[side] = (array(doc[side], key, (7,)) for key in (
            "joint_offsets_deg", "joint_zero_correction_deg", "gravity_compliance_rad_per_Nm"))
        c = compliance[side]
        if (np.max(np.abs(delta)) >= 5.95 or np.any(delta[5:] != 0) or np.any(c[::2] != 0)
                or np.any(c < 0) or np.any(c >= .00999)):
            raise ValueError("Joint corrections outside the fitted model")
        body.arm_offsets_rad[side] = np.radians(base + delta)
    body.table_plane = plane(env)
    kin.offsets_rad = np.concatenate([body.arm_offsets_rad[s] for s in SIDES])
    kin.sag = body.arm_sag = GravitySag(compliance, model=body)
    return kin, body
