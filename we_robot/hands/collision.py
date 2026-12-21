"""Sampled finger clearance in metres. Diagnostic only, never an actuator interlock."""
from functools import lru_cache
from itertools import combinations
from threading import Lock
import numpy as np
import json

from we_robot.kinematics import FINGERS, Hand, REFERENCE, URDF
from .fingertip_ik import link_in_hand


MARGIN_M = .006
NO_CONTACT = (9.0, None)  # Outside the reporting band. Never a measured distance.
FIXED_GAP = ("pinky_proximal", "ring_finger_proximal")


def _group(link):
    if link in ("base", "wrist"):
        return "palm"
    return next((f for f in FINGERS if link == f or link.startswith(f + "_")), None)


def _ignore(pair, rules):
    if not rules:
        return False
    if isinstance(rules[0], str):
        rules = [rules]
    fingers = {_group(link) for link in pair}
    return any({a, b} == fingers or (b == "*" and a in fingers and "palm" not in fingers)
               for a, b in rules)


def _palm_distance(body):
    """Count moving joints back to the hand mount. Welded links add no distance."""
    depth = 0
    while body is not None and _group(body.name[2:]) not in ("palm", None):
        depth += bool(body.joints)
        body = body.parent
    if body is None or _group(body.name[2:]) != "palm":
        raise ValueError("Finger must attach to the wrist or hand base")
    return depth


class HandCollision:
    def __init__(self, side):
        self.hand = Hand(side)
        self.lock = Lock()
        if REFERENCE:
            import mujoco as mj
            spec = mj.MjSpec.from_file(str(URDF))
            spec.compiler.fusestatic = False
            parts = URDF.parent / "meshes/collision"
            manifest = parts / "collision_parts.json"
            self.decomposed = manifest.is_file()
            mapping = json.loads(manifest.read_text())["meshes"] if self.decomposed else {}
            # One bit per finger. Only links beyond the first two moving joints
            # also accept the palm bit. The palm itself accepts no finger bits.
            palm = 1 << len(FINGERS)
            seen = set()
            for body in spec.bodies:
                group = _group(body.name[2:]) if body.name.startswith(side[0] + "_") else None
                shapes = [g for g in body.geoms if g.contype or g.conaffinity]
                if group is None:
                    for g in shapes:
                        g.contype = g.conaffinity = 0
                    continue
                if not shapes:
                    continue
                seen.add(group)
                if self.decomposed:
                    files = mapping.get(body.name, {}).get("parts")
                    if not files:
                        raise ValueError(f"Missing collision parts for {body.name}")
                    for g in shapes:
                        spec.delete(g)
                    shapes = []
                    for i, rel in enumerate(files):
                        file = (parts / rel).resolve(strict=True)
                        if not file.is_relative_to(parts.resolve()):
                            raise ValueError("Invalid collision part path")
                        name = f"part_{body.name}_{i}"
                        spec.add_mesh(name=name, file=str(file))
                        shapes.append(body.add_geom(type=mj.mjtGeom.mjGEOM_MESH, meshname=name))
                bit, mask = palm, 0
                if group != "palm":
                    bit = 1 << FINGERS.index(group)
                    mask = (palm - 1) ^ bit
                    if _palm_distance(body) > 2:
                        mask |= palm
                for g in shapes:
                    g.contype, g.conaffinity, g.margin = bit, mask, MARGIN_M
            if seen != set(FINGERS) | {"palm"}:
                raise ValueError("The URDF needs collision geometry on each finger and the palm")
            self.model = m = spec.compile()
            self.data = mj.MjData(m)
            self.indices = [int(m.joint(n).qposadr[0]) for n in self.hand.names]
            self.links = [m.body(i).name[2:] for i in m.geom_bodyid]

    def _contacts(self, q):
        q = np.asarray(q, float)
        if q.shape != (20,) or not np.isfinite(q).all():
            raise ValueError("Expected 20 finite joint angles in radians")
        if REFERENCE:
            import mujoco as mj
            with self.lock:
                self.data.qpos[self.indices] = q
                mj.mj_kinematics(self.model, self.data)
                mj.mj_collision(self.model, self.data)
                return [(float(c.dist), tuple(sorted(self.links[i] for i in c.geom)))
                        for c in self.data.contact if c.dist <= MARGIN_M]
        # In the schematic, use sampled spheres on each finger segment.
        samples = {}
        for f in FINGERS:
            nodes = [link_in_hand(self.hand, f"{self.hand.side[0]}_{f}_{p}", q)[:3, 3]
                     for p in ("proximal", "middle", "distal", "tip")]
            samples[f] = np.linspace(nodes[:-1], nodes[1:], 8).reshape(-1, 3)
        return [(float(np.linalg.norm(samples[a][:, None] - samples[b], axis=-1).min() - .014), (a, b))
                for a, b in combinations(FINGERS, 2)]

    def pair_gaps(self, q):
        contacts = self._contacts(q)
        return [(self._pair_min(contacts, a, b), (a, b)) for a, b in combinations(FINGERS, 2)]

    def clearance(self, q, ignore_fingers=None):
        return min(((d, pair) for d, pair in self._contacts(q)
                    if pair != FIXED_GAP and not _ignore(pair, ignore_fingers)), default=NO_CONTACT)

    @staticmethod
    def _pair_min(contacts, a, b):
        # A raw pair query includes the ring/little-finger structural gap.
        return min((d for d, pair in contacts
                    if {a, b} in (set(pair), {_group(x) for x in pair})), default=NO_CONTACT[0])

    def pair_clearance(self, q, finger_a, finger_b):
        return self._pair_min(self._contacts(q), finger_a, finger_b)

    def path_clearance(self, q_from, q_to, samples=21, ignore_fingers=None):
        if samples < 2:
            raise ValueError("Both endpoints must be sampled")
        return min((self.clearance(q, ignore_fingers) for q in np.linspace(q_from, q_to, samples)),
                   key=lambda result: result[0])


@lru_cache(maxsize=2)
def checker(side):
    return HandCollision(side)
