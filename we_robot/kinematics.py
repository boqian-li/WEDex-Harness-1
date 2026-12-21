"""Rigid transforms for a reference-layout URDF, or a schematic hand for offline use."""
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import ROOT

FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
FLEX = (0, 2, 3)
MOUNT_BASES = {"left": "l_base", "right": "r_base"}
FLANGE_TO_TCP = np.array([0., -.103, 0.])
REFERENCE = bool(os.environ.get("WEDEX_URDF"))
URDF = Path(os.environ["WEDEX_URDF"]).expanduser().resolve(strict=True) if REFERENCE else ROOT / "assets/local/robot.urdf"


def mount_delta(side):
    """Include any calibrated mount correction in the supplied URDF."""
    return np.zeros(3)


@dataclass(frozen=True)
class Pose:
    p: tuple
    q: tuple  # wxyz


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str
    kind: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


def _axis_angle(axis, theta):
    return Rotation.from_rotvec(np.asarray(axis) * theta).as_matrix()


def _xyz(node, key, default="0 0 0"):
    a = np.array((node.get(key, default) if node is not None else default).split(), float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f"Invalid {key} in robot description")
    return a


@lru_cache(maxsize=1)
def _tree():
    if not REFERENCE:
        raise RuntimeError("Set WEDEX_URDF to a reference-layout model before importing we_robot")
    tree = {}
    for j in ET.parse(URDF).getroot().findall("joint"):
        name, kind = j.attrib["name"], j.attrib["type"]
        child = j.find("child").attrib["link"]
        if kind not in ("fixed", "revolute") or child in tree or j.find("mimic") is not None:
            raise ValueError(f"Unsupported joint {name}")
        t = np.eye(4)
        t[:3, 3] = _xyz(j.find("origin"), "xyz")
        t[:3, :3] = Rotation.from_euler("xyz", _xyz(j.find("origin"), "rpy")).as_matrix()
        axis = _xyz(j.find("axis"), "xyz", "1 0 0")
        lo = hi = 0.
        if kind != "fixed":
            lim = j.find("limit")
            lo, hi = float(lim.attrib["lower"]), float(lim.attrib["upper"])
            if not np.isfinite([lo, hi]).all() or lo >= hi or np.linalg.norm(axis) < 1e-9:
                raise ValueError(f"Invalid joint bounds or axis for {name}")
            axis /= np.linalg.norm(axis)
        tree[child] = Joint(name, j.find("parent").attrib["link"], kind, t, axis, lo, hi)
    if len({j.name for j in tree.values()}) != len(tree):
        raise ValueError("Duplicate joint names")
    return tree


def _links(tree, link, stop=None):
    path = [link]
    while link in tree and link != stop:
        link = tree[link].parent
        if link in path:
            raise ValueError("Cycle in robot description")
        path.append(link)
    if stop and link != stop:
        raise ValueError(f"Chain does not reach {stop}")
    return path[::-1]


def _names(prefix, finger):
    joints = ("cmc_flex", "cmc_abd", "mcp", "ip") if finger == "thumb" else ("mcp_flex", "mcp_abd", "pip", "dip")
    return [f"{prefix}_{finger}_{j}" for j in joints]


def _schematic(side):
    """A toy skeleton for testing frames, indexing and step handling only."""
    tree = {}
    pre = side[0]
    for i, finger in enumerate(FINGERS):
        parent = MOUNT_BASES[side]
        for k, part in enumerate(("proximal", "proximal_abd", "middle", "distal", "tip")):
            child = f"{pre}_{finger}_{part}"
            t = np.eye(4)
            if k == 0:
                t[:3, 3] = [(2-i)*.023*(1 if side == "right" else -1), .02 if i == 0 else 0, -.04 if i == 0 else -.08]
            else:
                t[2, 3] = (0., 0., -.038, -.025, -.022)[k]
            axis = np.eye(3)[int(k == 1)]
            name = child if k == 4 else _names(pre, finger)[k]
            lo, hi = (-90, 90) if k == 1 else (-45, 120)
            tree[child] = Joint(name, parent, "fixed" if k == 4 else "revolute", t, axis, *np.radians([lo, hi]))
            parent = child
    return tree


class Hand:
    def __init__(self, side):
        self.side = side
        # The posture table is expressed in the common finger frame, after the
        # fixed rotation from the mechanical mount to the wrist.
        self._base = f"{side[0]}_wrist" if REFERENCE else MOUNT_BASES[side]
        self._by_child = _tree() if REFERENCE else _schematic(side)
        self.names = [n for f in FINGERS for n in _names(side[0], f)]
        self._index = {n: i for i, n in enumerate(self.names)}
        joints = {j.name: j for j in self._by_child.values()}
        self.lower, self.upper = np.array([(joints[n].lower, joints[n].upper) for n in self.names]).T

    def _chain(self, link):
        return _links(self._by_child, link, self._base)

    def tips(self, q):
        from .hands.fingertip_ik import link_in_hand
        return {f: link_in_hand(self, f"{self.side[0]}_{f}_tip", q)[:3, 3] for f in FINGERS}

    def curls(self, q):
        start = np.maximum(0., self.lower)
        fraction = (np.asarray(q) - start) / np.maximum(self.upper - start, 1e-9)
        flex = fraction.reshape(5, 4)[:, FLEX].mean(axis=1)
        return dict(zip(FINGERS, np.clip(flex, 0., 1.).tolist()))

    def gap(self, q):
        tips = self.tips(q)
        return float(np.linalg.norm(tips["thumb"] - tips["index_finger"]))


class HandPoints:
    def __init__(self):
        self.hands = {s: Hand(s) for s in MOUNT_BASES}
        self.mounts = {}
        for side, base in MOUNT_BASES.items():
            t = np.eye(4)
            if REFERENCE:
                joint = _tree()[base]
                if joint.parent != ArmFK.arm_link(side) or joint.kind != "fixed":
                    raise ValueError("Expected a fixed hand mount on the flange")
                wrist = _tree()[self.hands[side]._base]
                if wrist.parent != base or wrist.kind != "fixed":
                    raise ValueError("Expected a fixed wrist frame below the hand mount")
                t = joint.origin @ wrist.origin
            else:
                t[:3, 3] = FLANGE_TO_TCP
            self.mounts[side] = t

    def points(self, side, pose, q):
        rot = Rotation.from_quat(np.roll(pose.q, -1)).as_matrix()
        t = self.mounts[side]
        origin = np.asarray(pose.p) + rot @ (t[:3, 3] - FLANGE_TO_TCP)
        return {f: origin + rot @ t[:3, :3] @ p for f, p in self.hands[side].tips(q).items()}


class ArmFK:
    """Reference layout, left then right. Joint angles in radians."""
    def __init__(self):
        self.joints = {j.name: dict(type=j.kind, origin=j.origin, axis=j.axis) for j in _tree().values()}
        names = []
        for side in MOUNT_BASES:
            ns = [n for n in self.chain(self.arm_link(side)) if self.joints[n]["type"] != "fixed"]
            if len(ns) != 7:
                raise ValueError(f"Expected 7 joints on {side}")
            names.extend(ns)
        self.arm_model = names, self.joints
        by_name = {j.name: j for j in _tree().values()}
        self._bounds = np.array([(by_name[n].lower, by_name[n].upper) for n in names]).T

    @staticmethod
    def arm_link(side):
        return "Link7_" + MOUNT_BASES[side][0].upper()

    def chain(self, link):
        return [_tree()[c].name for c in _links(_tree(), link)[1:]]

    def limits(self):
        return self._bounds.copy()

    def tcp(self, side, radians):
        from .body import _FastArm
        q = np.asarray(radians, float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("Expected seven finite angles")
        p, r, *_ = _FastArm(self, side).frames(q)
        return Pose(tuple(p), tuple(np.roll(Rotation.from_matrix(r).as_quat(), 1)))
