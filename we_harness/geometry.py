"""Kinematic read-outs and two-view triangulation (pure geometry, no policy)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from we_harness.backends.base import SIDES, Camera, Snapshot

WRIST = {"left": "wrist_left", "right": "wrist_right"}


@lru_cache(maxsize=1)
def _points():
    from we_robot.kinematics import HandPoints

    return HandPoints()


@lru_cache(maxsize=2)
def _hand(side):
    from we_robot.kinematics import Hand

    return Hand(side)


def hand_points(snap: Snapshot, side: str, hand_deg=None) -> dict[str, np.ndarray]:
    from we_robot.kinematics import Pose

    q = snap.hand_deg[side] if hand_deg is None else hand_deg
    pose = Pose(tuple(snap.tcp_p[side]), tuple(snap.tcp_q[side]))
    return {"tcp": snap.tcp_p[side], **_points().points(side, pose, np.radians(q))}


def pad_points(snap: Snapshot, side: str) -> dict[str, np.ndarray]:
    """Every finger's pad point (the centre of the soft side that touches a pinched object, about 1 cm back from the
    tip, also the `pad` of move_fingertip), in the base frame at measured joint angles."""
    from we_robot.hands import fingertip_ik

    pads = fingertip_ik.pads(_hand(side), np.radians(np.asarray(snap.hand_deg[side], float)))
    return {f: to_base(snap, side, p) for f, p in pads.items()}


def grasp_centre(snap: Snapshot, side: str) -> np.ndarray:
    """Thumb–index fingertip midpoint (base frame). The `tip_midpoint` reference."""
    pts = hand_points(snap, side)
    return (pts["thumb"] + pts["index_finger"]) / 2


# ── hand frame and reference points ───────────────────────────────────────

#: `move_palm` reference choices besides "posture" (the current posture's own
#: reference point from the library).
REFERENCES = ("posture", "approach", "press", "tip_midpoint", "thumb_tip", "index_tip", "palm_centre", "tcp")
#: Named finger points support references, midpoints and axes through pairs of points. In <finger>_<part>, tip
#: is the fingertip and pad is the pad centre
#: (about 1 cm back from the tip), distal / middle / proximal = the centre of that phalanx on its axis (the hand
#: model's links, the same words the clearance report uses). All for the hand's measured joints.
HAND_POINT_FINGERS = {"thumb": "thumb", "index": "index_finger", "middle": "middle_finger", "ring": "ring_finger",
                      "little": "pinky"}
HAND_POINT_PARTS = ("tip", "pad", "distal", "middle", "proximal")
#: The finger joints as points: the joint's centre, named as the state names the
#: joint (the origin of the link that joint turns).
HAND_POINT_JOINTS = {"thumb": ("cmc_flex", "cmc_abd", "mcp", "ip"),
                     **{f: ("mcp_flex", "mcp_abd", "pip", "dip") for f in ("index", "middle", "ring", "little")}}
HAND_POINTS = tuple(f"{f}_{p}" for f in HAND_POINT_FINGERS for p in (*HAND_POINT_PARTS, *HAND_POINT_JOINTS[f]))
#: Points besides HAND_POINTS that `between` / `points` axes / `reference_points` accept.
OTHER_HAND_POINTS = ("palm_centre", "thumb_tip", "index_tip", "tip_midpoint")
#: Palm surface centre, right hand (hand frame, m); the left hand mirrors x.
PALM_CENTRE_RIGHT = np.array([-0.010, 0.006, -0.050])


def hand_frame(tcp_p, tcp_q, side: str) -> tuple[np.ndarray, np.ndarray]:
    """(origin, R): a hand-frame point x is at origin + R @ x in the base frame.
    Hand frame: +y out of the palm, -z along the fingers, +x toward the thumb
    (right hand) / the little finger (left hand)."""
    from scipy.spatial.transform import Rotation

    from we_robot.kinematics import FLANGE_TO_TCP

    w, x, y, z = tcp_q
    rot = Rotation.from_quat([x, y, z, w]).as_matrix()
    mount = _points().mounts[side]
    return np.asarray(tcp_p, float) + rot @ (mount[:3, 3] - FLANGE_TO_TCP), rot @ mount[:3, :3]


def to_base(snap: Snapshot, side: str, x_hand) -> np.ndarray:
    o, r = hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
    return o + r @ np.asarray(x_hand, float)


def hand_point_hand(side: str, name: str, hand_deg) -> np.ndarray:
    """One of HAND_POINTS in the hand frame for these joints (deg)."""
    from we_robot.hands import fingertip_ik

    if name not in HAND_POINTS:
        raise ValueError(f"unknown hand point `{name}`; one of {', '.join(HAND_POINTS)}")
    fw, part = name.split("_", 1)
    f = HAND_POINT_FINGERS[fw]
    h = _hand(side)
    q = np.radians(np.asarray(hand_deg, float))
    pre = "r_" if side == "right" else "l_"
    if part in HAND_POINT_JOINTS[fw]:
        joint = f"{pre}{f}_{part}"
        child = next(c for c, j in h._by_child.items() if j.name == joint)
        return np.asarray(fingertip_ik.link_in_hand(h, child, q)[:3, 3], float)
    if part == "tip":
        return h.tips(q)[f]
    if part == "pad":
        return fingertip_ik.pads(h, q)[f]
    links = {"proximal": ("proximal_abd", "middle"), "middle": ("middle", "distal"), "distal": ("distal", "tip")}[part]
    a, b = (fingertip_ik.link_in_hand(h, f"{pre}{f}_{ln}", q)[:3, 3] for ln in links)
    return (np.asarray(a, float) + np.asarray(b, float)) / 2


def hand_axes_matrix(side: str) -> np.ndarray:
    """Hand-frame components of the three hand axes the state reports, as columns: thumb side, palm normal,
    finger direction. A vector [a, b, c] given along those axes is `hand_axes_matrix(side) @ [a, b, c]` in the hand
    frame (+x toward the thumb on the right hand / the little finger on the left, +y out of the palm, -z along the
    fingers), so `hand_axes(...)` = R @ these columns."""
    sx = 1.0 if side == "right" else -1.0
    return np.diag([sx, 1.0, -1.0])


def split_offset(choice: str) -> tuple[str, np.ndarray | None]:
    """`<reference>|offset:a,b,c` -> (reference, [a, b, c] along thumb side / palm normal / finger direction)."""
    if "|offset:" not in (choice or ""):
        return choice, None
    base, off = choice.split("|offset:", 1)
    return base, np.asarray([float(x) for x in off.split(",")], float)


def split_at(choice: str) -> tuple[str, float | None]:
    """Read the optional posture parameter in `posture|at:v`. Return (choice, None) for other references.
    Split off `|offset:` before calling."""
    if "|at:" not in (choice or ""):
        return choice, None
    base, v = choice.split("|at:", 1)
    return base, float(v)


def _num(x) -> str:
    """A number for the canonical reference strings: no '+' (it separates points), e.g. 1e+06 -> 1e06."""
    return f"{float(x):.10g}".replace("e+", "e")


def reference_spec(a: dict) -> tuple[str | None, str]:
    """Return a canonical hand reference and any error for move_palm or move_both. Accept a named reference
    (REFERENCES), hand point (HAND_POINTS), `midpoint` or `between` of two
    `reference_points` (`between` at `reference_fraction` t: a + t (b - a); midpoint = t 0.5); `reference_offset`
    [a, b, c] (m, along thumb side, palm normal, finger direction) is added to whichever point. Canonical forms:
    `between:<a>+<b>@<t>` and `...|offset:a,b,c`; an already canonical string passes unchanged. `reference_at` (a
    number, only with reference posture): the posture's reference as it will be at that parameter value, `posture|at:v`
    (before any `|offset:`)."""
    ref = a.get("reference") or "posture"
    if ref.startswith(("midpoint:", "between:", "weighted:")) or "|offset:" in ref or "|at:" in ref:
        return ref, ""
    at = a.get("reference_at")
    if at is not None:
        if ref != "posture":
            return None, (f"reference_at needs reference \"posture\" (it is a value of the posture's parameter at which "
                          f"the posture's reference point is taken); got reference `{ref}`; give reference_at null")
        try:
            at = float(at)
        except (TypeError, ValueError):
            return None, "reference_at must be a number (the posture's parameter value) or null"
        if not np.isfinite(at):
            return None, "reference_at must be a finite number or null"
    if ref in ("midpoint", "between", "weighted"):
        pts = [p for p in (a.get("reference_points") or []) if p]
        if ref != "weighted" and len(pts) != 2:
            return None, f"reference {ref} needs reference_points: two hand points"
        if ref == "weighted" and not 2 <= len(pts) <= 5:
            return None, "reference weighted needs reference_points: two to five hand points"
        bad = [p for p in pts if p not in HAND_POINTS and p not in OTHER_HAND_POINTS]
        if bad:
            return None, (f"unknown hand point(s) {bad}; one of {', '.join(HAND_POINTS)}, "
                          f"{', '.join(OTHER_HAND_POINTS)}")
        if ref == "weighted":
            w = [float(x) for x in (a.get("reference_weights") or [])]
            if len(w) != len(pts):
                return None, "reference weighted needs reference_weights: one weight per reference point"
            if abs(sum(w)) < 1e-6:
                return None, "reference_weights must not sum to 0 (the point is the weighted sum divided by their sum)"
            ref = "weighted:" + "+".join(f"{p}*{_num(x)}" for p, x in zip(pts, w))
        else:
            t = 0.5 if ref == "midpoint" else a.get("reference_fraction")
            if t is None:
                return None, "reference between needs reference_fraction (0 = the first point, 1 = the second)"
            ref = f"between:{pts[0]}+{pts[1]}@{_num(t)}"
    elif ref not in REFERENCES and ref not in HAND_POINTS:
        return None, f"unknown reference `{ref}`"
    if at is not None:
        ref += "|at:" + _num(at)
    off = a.get("reference_offset")
    if off is not None and len(off) > 0:
        if len(off) != 3:
            return None, "reference_offset must be [a, b, c] (m, along thumb side, palm normal, finger direction)"
        ref += "|offset:" + ",".join(_num(x) for x in off)
    return ref, ""


def reference_label(choice: str) -> str:
    """Words for a canonical reference choice (reports)."""
    base, off = split_offset(choice)
    base, at = split_at(base)
    if at is not None:
        base = f"{base} reference as at parameter value {at:g}"
    if base.startswith("between:"):
        pts, t = base[len("between:"):].split("@")
        p0, p1 = pts.split("+")
        base = (f"midpoint of {p0} and {p1}" if abs(float(t) - 0.5) < 1e-9
                else f"the point {float(t):g} of the way from {p0} to {p1}")
    elif base.startswith("midpoint:"):
        base = f"midpoint of {base[len('midpoint:'):].replace('+', ' and ')}"
    elif base.startswith("weighted:"):
        terms = [t.split("*") for t in base[len("weighted:"):].split("+")]
        base = "weighted mean of " + ", ".join(f"{p} (weight {w})" for p, w in terms)
    if off is not None:
        base += (f" + offset {[round(float(x), 4) for x in off]} m (thumb side, palm normal, finger direction)")
    return base


def named_point_hand(side: str, name: str, hand_deg) -> np.ndarray:
    """A non-posture reference in the hand frame for these joints: one of REFERENCES (but posture / approach / press / tcp),
    one of HAND_POINTS, `midpoint:<a>+<b>`, `between:<a>+<b>@<t>`, each optionally with `|offset:a,b,c`."""
    base, off = split_offset(name)
    if off is not None:
        return named_point_hand(side, base, hand_deg) + hand_axes_matrix(side) @ off
    if name.startswith("midpoint:"):
        a, b = name[len("midpoint:"):].split("+")
        return (named_point_hand(side, a, hand_deg) + named_point_hand(side, b, hand_deg)) / 2
    if name.startswith("weighted:"):
        terms = [t.split("*") for t in name[len("weighted:"):].split("+")]
        w = np.asarray([float(x) for _, x in terms])
        pts = np.asarray([named_point_hand(side, p, hand_deg) for p, _ in terms])
        return (w[:, None] * pts).sum(axis=0) / w.sum()
    if name.startswith("between:"):
        pts, t = name[len("between:"):].split("@")
        a, b = pts.split("+")
        pa, pb = named_point_hand(side, a, hand_deg), named_point_hand(side, b, hand_deg)
        return pa + float(t) * (pb - pa)
    if name in HAND_POINTS:
        return hand_point_hand(side, name, hand_deg)
    tips = _hand(side).tips(np.radians(hand_deg))
    if name == "tip_midpoint":
        return (tips["thumb"] + tips["index_finger"]) / 2
    if name == "thumb_tip":
        return tips["thumb"]
    if name == "index_tip":
        return tips["index_finger"]
    if name == "palm_centre":
        return PALM_CENTRE_RIGHT * ([1, 1, 1] if side == "right" else [-1, 1, 1])
    raise ValueError(f"unknown reference `{name}`; choose one of {', '.join(REFERENCES)}, a hand point "
                     f"({', '.join(HAND_POINTS)}) or midpoint with reference_points")


def hand_axes(snap: Snapshot, side: str) -> dict[str, np.ndarray]:
    """Unit vectors of the hand in the base frame."""
    _, r = hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
    thumb_x = 1.0 if side == "right" else -1.0
    return {"palm_normal": r @ [0, 1.0, 0], "finger_direction": r @ [0, 0, -1.0], "thumb_side": r @ [thumb_x, 0, 0]}


_WORDS = {0: ("forward", "back"), 1: ("left", "right"), 2: ("up", "down")}


def direction_words(v) -> str:
    """Base-frame direction in words, strongest component first: [0.1, 0, -0.99] -> 'down'."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    parts = []
    for i in np.argsort(-np.abs(v)):
        a = abs(v[i])
        if a < 0.3:
            continue
        word = _WORDS[i][0 if v[i] > 0 else 1]
        parts.append(word if a >= 0.5 else f"slightly {word}")
    return "-".join(parts) if parts else "?"


def aperture_mm(snap: Snapshot, side: str) -> float:
    return float(_hand(side).gap(np.radians(snap.hand_deg[side])) * 1000)


def curls(snap: Snapshot, side: str) -> dict[str, float]:
    return _hand(side).curls(np.radians(snap.hand_deg[side]))


def table_at(snap: Snapshot, x: float, y: float) -> float:
    """Table height under (x, y): the station's fitted plane when the backend has one (snapshot extra
    `table_plane` = (slope_x, slope_y, z0)), else the constant table_z."""
    p = (snap.extra or {}).get("table_plane")
    return snap.table_z if not p else float(p[2] + p[0] * x + p[1] * y)


def over_table(snap: Snapshot, point) -> float:
    return float(point[2]) - table_at(snap, float(point[0]), float(point[1]))


def lowest_tip_over_table(snap: Snapshot, side: str) -> float:
    pts = hand_points(snap, side)
    return min(over_table(snap, v) for k, v in pts.items() if k != "tcp")


def wrist_camera_over_table(snap: Snapshot, side: str) -> float | None:
    cam = snap.cameras.get(WRIST[side])
    return None if cam is None else over_table(snap, cam.T_world_optical[:3, 3])


def hand_gap(snap: Snapshot) -> float:
    a, b = hand_points(snap, "left"), hand_points(snap, "right")
    return min(float(np.linalg.norm(x - y)) for x in a.values() for y in b.values())


# ── triangulation ─────────────────────────────────────────────────────────


def pixel_ray(cam: Camera, pixel) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    pts = np.asarray([[pixel]], float)
    norm = cv2.undistortPoints(pts, cam.K, cam.distortion).reshape(2)
    d_cam = np.array([norm[0], norm[1], 1.0])
    r, o = cam.T_world_optical[:3, :3], cam.T_world_optical[:3, 3]
    d = r @ d_cam
    return o, d / np.linalg.norm(d)


#: The head camera's depth measures an object from the surfaces facing it: its centre lies about this much toward the
#: camera from the real one, and visible extents read about this much wider (mask and depth edges). One place for the
#: numbers the system prompt, the measure_object description and its corrected values give.
HEAD_CENTRE_BIAS_M = 0.005
HEAD_EXTENT_BIAS_M = 0.007


def pixel_on_plane(cam: Camera, pixel, point, normal) -> dict:
    """Intersect a calibrated camera ray with a known plane. Returns {"ok", "xyz", "range_m"
    (camera to the point), "ray_to_plane_deg" (0 = grazing, 90 = straight at it), "mm_per_px" (how far the point moves
    on the plane per pixel of marking error), "mm_per_mm_plane" (how far it moves per mm the plane is off along its
    normal)}, or ok False with "why" (the ray parallel to the plane, or the plane behind the camera)."""
    o, d = pixel_ray(cam, pixel)
    n = np.asarray(normal, float)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    den = float(d @ n)
    if abs(den) < 1e-6:
        return {"ok": False, "why": "the view ray runs parallel to the plane"}
    t = float((np.asarray(point, float) - o) @ n) / den
    if t <= 0:
        return {"ok": False, "why": "the plane is behind the camera along this ray"}
    s = abs(den)                                     # sin of the angle between the ray and the plane
    fx = float(np.asarray(cam.K, float)[0, 0])
    return {"ok": True, "xyz": o + t * d, "range_m": t, "ray_to_plane_deg": float(np.degrees(np.arcsin(min(1.0, s)))),
            "mm_per_px": t / fx / s * 1000.0, "mm_per_mm_plane": float(np.sqrt(max(0.0, 1.0 - s * s)) / s)}


def circle_on_plane(points, normal) -> dict | None:
    """A circle fitted to three or more points lying in a plane with this normal (least squares in the plane): centre,
    diameter, each point's distance from the circle (mm, signed: + outside). None with fewer than three points or
    points on one line."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return None
    n = np.asarray(normal, float)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    c0 = P.mean(0)
    xy = np.c_[(P - c0) @ u, (P - c0) @ v]
    A = np.c_[2 * xy, np.ones(len(xy))]
    sol, *_ = np.linalg.lstsq(A, (xy ** 2).sum(1), rcond=None)
    cx, cy, k = sol
    r2 = k + cx * cx + cy * cy
    if not np.isfinite(r2) or r2 <= 0 or np.linalg.matrix_rank(A) < 3:
        return None
    r = float(np.sqrt(r2))
    res = np.linalg.norm(xy - [cx, cy], axis=1) - r
    return {"centre": c0 + cx * u + cy * v, "diameter_m": 2 * r, "residuals_mm": res * 1000.0,
            "rms_mm": float(np.sqrt(np.mean(res ** 2)) * 1000.0)}


def project(cam: Camera, x: np.ndarray) -> np.ndarray | None:
    import cv2

    t = np.linalg.inv(cam.T_world_optical)
    xc = t[:3, :3] @ x + t[:3, 3]
    if xc[2] <= 0:
        return None
    rvec, _ = cv2.Rodrigues(np.eye(3))
    p, _ = cv2.projectPoints(xc.reshape(1, 1, 3), rvec, np.zeros(3), cam.K, cam.distortion)
    return p.reshape(2)


def triangulate(cams: list[Camera], pixels: list) -> dict:
    """Least-squares point closest to all rays; per-view reprojection error;
    ray-to-point distances. `ok` when every ray passes within 1.5 cm of the
    point and every view reprojects within 15 px per 640 px of image width."""
    rays = [pixel_ray(c, p) for c, p in zip(cams, pixels)]
    a, b = np.zeros((3, 3)), np.zeros(3)
    for o, d in rays:
        m = np.eye(3) - np.outer(d, d)
        a += m
        b += m @ o
    x = np.linalg.solve(a, b)
    dist = [float(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (x - o))) for o, d in rays]
    reproj = []
    for c, p in zip(cams, pixels):
        q = project(c, x)
        reproj.append(None if q is None else float(np.linalg.norm(q - np.asarray(p, float))))
    behind = any(float(np.dot(x - o, d)) <= 0 for o, d in rays)
    limits = [15.0 * max(1.0, (c.width or 640) / 640.0) for c in cams]
    ok = (not behind) and max(dist) < 0.015 and all(r is not None and r < lim for r, lim in zip(reproj, limits))
    return {"xyz": x, "ray_distance_m": dist, "reprojection_px": reproj, "ok": ok, "behind_camera": behind}


def side_summary(snap: Snapshot) -> dict[str, dict]:
    out = {}
    for s in SIDES:
        out[s] = {
            "tip_midpoint": grasp_centre(snap, s),
            "axes": hand_axes(snap, s),
            "tcp": snap.tcp_p[s],
            "aperture_mm": aperture_mm(snap, s),
            "lowest_tip_over_table_m": lowest_tip_over_table(snap, s),
            "wrist_camera_over_table_m": wrist_camera_over_table(snap, s),
            "curls": curls(snap, s),
        }
    return out
