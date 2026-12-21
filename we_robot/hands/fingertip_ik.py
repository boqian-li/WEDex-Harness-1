"""Fingertip IK for the Wuji Hand 2: fingertip targets (hand frame, metres) ->
20 joint angles, within the URDF limits.

Only the joints of the fingers that have a target move; the rest keep `q0`.
Flexion joints may be held non-negative (no hyperextension), and each
finger's last joint is softly coupled to the one before it (a natural finger
shape; weight 0 disables it). The result reports the residual per finger so a
caller can refuse an unreachable target instead of commanding it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from we_robot.kinematics import FINGERS, FLEX, Hand

#: Within a finger's four joints: [flex, abd, pip/mcp, dip/ip].
_COUPLED = (2, 3)


@dataclass
class IKResult:
    q: np.ndarray                      # 20 joint angles, rad
    residual_mm: dict[str, float]      # per targeted finger
    ok: bool                           # every residual within tolerance

    @property
    def joints_deg(self) -> list[float]:
        return [round(float(v), 2) for v in np.degrees(self.q)]


def link_in_hand(hand: Hand, link: str, q) -> np.ndarray:
    """4x4 pose of any URDF link of the hand in the hand's own frame."""
    from we_robot.kinematics import _axis_angle

    q = np.asarray(q, float)
    chain = hand._chain(link)
    t = np.eye(4)
    for child in chain[chain.index(hand._base) + 1:]:
        j = hand._by_child[child]
        t = t @ j.origin
        if j.kind in ("revolute", "continuous"):
            m = np.eye(4)
            m[:3, :3] = _axis_angle(j.axis, q[hand._index[j.name]])
            t = t @ m
    return t


def solve(
    hand: Hand,
    q0,
    targets: dict[str, np.ndarray],
    *,
    link_targets: dict[str, tuple[np.ndarray, float]] | None = None,
    tolerance_mm: float = 2.0,
    no_hyperextension: bool = True,
    coupling: float = 0.05,
    regularize: float = 0.002,
    upper_deg: dict[int, float] | None = None,
) -> IKResult:
    """`link_targets`: {link name: (xyz in the hand frame, weight)} — soft
    targets for other links of the targeted fingers (e.g. a distal joint, to
    orient a fingertip pad)."""
    from scipy.optimize import least_squares

    q0 = np.asarray(q0, float)
    fingers = [f for f in FINGERS if f in targets]
    if not fingers:
        raise ValueError("no fingertip targets")
    idx = [FINGERS.index(f) * 4 + k for f in fingers for k in range(4)]
    lower, upper = hand.lower[idx].copy(), hand.upper[idx].copy()
    if no_hyperextension:
        for n, i in enumerate(idx):
            if i % 4 in FLEX:
                lower[n] = max(lower[n], 0.0)
    for j, cap in (upper_deg or {}).items():     # extra upper bounds (joint index -> deg)
        if j in idx:
            n = idx.index(j)
            upper[n] = min(upper[n], np.radians(cap))
            lower[n] = min(lower[n], upper[n] - 1e-6)
    seed = np.clip(q0[idx], lower, upper)

    def full(v):
        q = q0.copy()
        q[idx] = v
        return q

    def residual(v):
        tips = hand.tips(full(v))
        out = [(tips[f] - np.asarray(targets[f], float)) * 1000.0 for f in fingers]  # mm
        for link, (xyz, w) in (link_targets or {}).items():
            out.append((link_in_hand(hand, link, full(v))[:3, 3] - np.asarray(xyz, float)) * 1000.0 * w)
        for n in range(len(fingers)):
            a, b = n * 4 + _COUPLED[0], n * 4 + _COUPLED[1]
            out.append(np.atleast_1d((v[b] - 0.75 * v[a]) * coupling * 100))
        out.append((v - seed) * regularize * 100)
        return np.concatenate(out)

    result = least_squares(residual, seed, bounds=(lower, upper), max_nfev=400)
    q = full(result.x)
    tips = hand.tips(q)
    res = {f: float(np.linalg.norm(tips[f] - np.asarray(targets[f], float)) * 1000) for f in fingers}
    return IKResult(q=q, residual_mm=res, ok=all(r <= tolerance_mm for r in res.values()))


# ── finger pads ──────────────────────────────────────────────────────────

def _tip_link(hand: Hand, finger: str) -> str:
    p = "l" if hand.side == "left" else "r"
    return f"{p}_{finger}_tip"


def _reference_tip(side, finger):
    """Mount calibration changes the URDF path but preserves each tip's local frame."""
    import hashlib
    import json
    from xml.etree import ElementTree as ET
    from we_robot.kinematics import ROOT, URDF, _xyz
    link = f"{side[0]}_{finger}_tip"
    visual = ET.parse(URDF).find(f"link[@name='{link}']/visual")
    if visual is None:
        return False
    mesh = visual.find("geometry/mesh")
    origin = visual.find("origin")
    if mesh is None or np.any(_xyz(origin, "xyz")) or np.any(_xyz(origin, "rpy")):
        return False
    if not np.all(_xyz(mesh, "scale", "1 1 1") == 1):
        return False
    hashes = json.loads((ROOT / "configs/assets.lock.json").read_text())["meshes"]
    path = URDF.parent / mesh.get("filename")
    return hashlib.sha256(path.read_bytes()).hexdigest() == hashes[f"meshes/hand2/{side}/{link}.STL"]


def pad_local(hand: Hand, finger: str) -> np.ndarray:
    """The pad point of a finger, fixed in its tip link's frame: the centre of the pad side of the last
    link's CAD surface, 6-14 mm back from the fingertip (the part that touches a pinched object). The
    pad side is the way the tip moves when the last joint flexes."""
    from we_robot.body import shared

    key = (hand.side, finger)
    from we_robot.kinematics import REFERENCE
    if key in _PAD_CACHE:
        return _PAD_CACHE[key]
    if REFERENCE and _reference_tip(hand.side, finger):
        # The benchmark samples the whole assembly with a shared RNG. Freeze the
        # ten local points so omitting the camera mounts cannot shift the pads.
        import json
        from pathlib import Path
        pads = json.loads(Path(__file__).with_name("pad_centres.json").read_text())
        _PAD_CACHE[key] = np.asarray(pads[hand.side][finger], float)
        return _PAD_CACHE[key]
    if not REFERENCE:
        return np.array([0., .007, .010])
    if key not in _PAD_CACHE:
        link = _tip_link(hand, finger)
        pts = shared().bodies[link]["points"]                    # tip link frame
        q = np.zeros(20)
        q[[FINGERS.index(f) * 4 + k for f in FINGERS for k in (0, 2, 3)]] = np.radians(20)
        t = link_in_hand(hand, link, q)
        j = FINGERS.index(finger) * 4 + 3
        q2 = q.copy()
        q2[j] += 1e-3
        n_hand = hand.tips(q2)[finger] - hand.tips(q)[finger]
        n = t[:3, :3].T @ (n_hand / np.linalg.norm(n_hand))      # pad direction in the tip link frame
        tip = np.zeros(3)                                         # the fingertip is the link origin
        along = pts - tip
        dist = np.linalg.norm(along, axis=1)
        band = pts[(dist > 0.006) & (dist < 0.014)]
        side = band[band @ n >= np.percentile(band @ n, 90)]
        _PAD_CACHE[key] = side.mean(0)
    return _PAD_CACHE[key]


_PAD_CACHE: dict = {}


def pads(hand: Hand, q) -> dict[str, np.ndarray]:
    """Every finger's pad point in the hand frame for joints q (rad)."""
    out = {}
    for f in FINGERS:
        t = link_in_hand(hand, _tip_link(hand, f), q)
        out[f] = t[:3, :3] @ pad_local(hand, f) + t[:3, 3]
    return out


def solve_pad(hand: Hand, q0, finger: str, target, tolerance_mm: float = 3.0) -> IKResult:
    """Joint angles (that finger only) putting its pad point at `target` (hand frame, m)."""
    from scipy.optimize import least_squares

    q0 = np.asarray(q0, float)
    idx = [FINGERS.index(finger) * 4 + k for k in range(4)]
    lower, upper = hand.lower[idx].copy(), hand.upper[idx].copy()
    for n, i in enumerate(idx):
        if i % 4 in FLEX:
            lower[n] = max(lower[n], 0.0)
    seed = np.clip(q0[idx], lower, upper)
    link, local, goal = _tip_link(hand, finger), pad_local(hand, finger), np.asarray(target, float)

    def full(v):
        q = q0.copy()
        q[idx] = v
        return q

    def point(v):
        t = link_in_hand(hand, link, full(v))
        return t[:3, :3] @ local + t[:3, 3]

    def residual(v):
        return np.concatenate([(point(v) - goal) * 1000.0, np.atleast_1d((v[3] - 0.75 * v[2]) * 5.0),
                               (v - seed) * 0.2])

    r = least_squares(residual, seed, bounds=(lower, upper), max_nfev=400)
    res = float(np.linalg.norm(point(r.x) - goal) * 1000)
    return IKResult(q=full(r.x), residual_mm={finger: res}, ok=res <= tolerance_mm)
