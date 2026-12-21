"""Whole-body clearances of the dual-arm robot from its CAD meshes (common layer: embodiment geometry).

Point checks at the TCP, fingertips and camera centre can miss a nearby forearm or mount. Forward kinematics
places each part for the following per-side checks.

  lowest(...)      the lowest non-finger part (arm links, flange/hand adapters, wrist camera mount and
                   housing, palm) and the lowest finger part, as z in the base frame
  arms_gap(...)    the smallest distance between any part of the left side and any part of the right
  self_gap(...)    the smallest distance between parts of ONE side that are at least 3 links apart in the
                   kinematic tree (a hand, its camera or a finger against its own forearm), fingers
                   against fingers and against their own palm excluded (the hand's own collision checker
                   covers those)
  fixed_gap(...)   the smallest distance between a side's moving parts and the fixed body (stand, arm
                   bases, head camera and its mount)

Use the original URDF meshes because convex decomposition may enlarge the links. Sample each surface at
roughly 3 mm spacing, including all vertices and additional area-weighted points. This preserves the lowest
point on the mesh.

    body = shared()
    body.lowest(arm_rad={"left": q7, "right": q7}, hand_rad={"left": q20, "right": q20})

`predict_arm(kin, side, q14, dp, rot_deg)` gives the joint angles after a small base-frame TCP step
(damped least squares from the current joints), so a step can be checked before it is sent. The
controller's own IK may pick a slightly different elbow; for steps of a few cm the difference is small.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
from we_robot.kinematics import URDF  # noqa: E402
TCP_OFFSET = np.array([0.0, -0.103, 0.0])   # TCP = Link7 + this (Link7 frame), as everywhere in the stack
SPACING_M = 0.003                            # surface sample spacing
COARSE_M = 0.01                              # first-pass voxel size
FIXED = ("Link_Base", "Link_Stand", "Base_L", "Base_R", "top_camera_mount", "top_camera")


def _side_of(body: str) -> str | None:
    if body in FIXED:
        return None
    if body.endswith("_L") or body.endswith("_left") or body.startswith("l_"):
        return "left"
    if body.endswith("_R") or body.endswith("_right") or body.startswith("r_"):
        return "right"
    return None


def _is_finger(body: str) -> bool:
    return any(k in body for k in ("thumb", "finger", "pinky"))


def _is_palm(body: str) -> bool:
    return body in ("l_wrist", "r_wrist", "l_base", "r_base")


def is_hand_part(body: str) -> bool:
    """A palm or finger body (the hand itself, not its adapter or camera)."""
    return _is_finger(body) or _is_palm(body)


def part_name(body: str) -> str:
    """Words for a body, as a model reads them."""
    b = (body or "").lower()
    if "camera_mount" in b:
        return "wrist camera (mount and housing)"
    if "wrist_camera" in b:
        return "wrist camera housing"
    if "adapter" in b:
        return "wrist adapter"
    if b.startswith(("link5", "link4", "link3", "link2", "link1")):
        return f"arm link {b[4]}"
    if b.startswith(("link6", "link7")):
        return f"wrist (arm link {b[4]})"
    if _is_palm(body):
        return "palm"
    if b in ("link_stand", "link_base"):
        return "robot stand"
    if b.startswith("base_"):
        return "arm base"
    if "top_camera" in b:
        return "head camera mount"
    return body.split("_", 1)[1].replace("_", " ") if _is_finger(body) else body


def _sample_surface(verts: np.ndarray, faces: np.ndarray, spacing: float, rng) -> np.ndarray:
    tri = verts[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    n = int(min(60000, max(0, np.ceil(area.sum() / spacing ** 2))))
    if n == 0 or area.sum() <= 0:
        return verts
    idx = rng.choice(len(faces), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[idx]
    pts = t[:, 0] + (t[:, 1] - t[:, 0]) * u[:, None] + (t[:, 2] - t[:, 0]) * v[:, None]
    return np.vstack([verts, pts])


class GravitySag:
    """A station's arm droop under gravity: joint angle actually reached =
    measured + calibration offsets + compliance (rad per N*m, per joint) x the joint's gravity torque at that pose
    (MuJoCo, the URDF's masses, both hands open). The arm's encoders sit before the gearbox and link flex, so a loaded
    joint can sit lower than its reading suggests. Apply `delta` consistently in measurement, IK and body
    geometry."""

    def __init__(self, compliance: dict, model=None):
        import mujoco

        self.mj = mujoco
        self.c = {s: np.asarray(compliance.get(s, np.zeros(7)), float) for s in ("left", "right")}
        self.m = (model or shared()).m
        self.d = mujoco.MjData(self.m)
        self.adr = {s: [self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"Joint{i}_{s[0].upper()}")]
                        for i in range(1, 8)] for s in ("left", "right")}
        self.dof = {s: [self.m.jnt_dofadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"Joint{i}_{s[0].upper()}")]
                        for i in range(1, 8)] for s in ("left", "right")}
        self.res = np.zeros(self.m.nv)

    def torques(self, side: str, q7) -> np.ndarray:
        """Gravity torque at each joint of one arm (N*m) at these (offset) angles, the other arm and the hands at 0."""
        self.d.qpos[:] = 0
        self.d.qpos[self.adr[side]] = np.asarray(q7, float)
        self.d.qvel[:] = 0
        self.mj.mj_kinematics(self.m, self.d)
        self.mj.mj_comPos(self.m, self.d)
        self.mj.mj_rne(self.m, self.d, 0, self.res)
        return self.res[self.dof[side]].copy()

    def delta(self, side: str, q7) -> np.ndarray:
        c = self.c[side]
        return np.zeros(7) if not c.any() else c * self.torques(side, q7)


class BodyClearance:
    def __init__(self, urdf: Path = URDF, spacing: float = SPACING_M):
        import mujoco

        spec = mujoco.MjSpec.from_file(str(urdf))
        spec.compiler.fusestatic = False
        # the station's correction of where each hand sits on its flange (mount calibration), in force when
        # this model is built
        from we_robot.kinematics import MOUNT_BASES, mount_delta

        self.mount_delta = {}
        for side, base in MOUNT_BASES.items():
            b = spec.body(base)
            if b is not None:
                b.pos = np.asarray(b.pos, float) + mount_delta(side)
            self.mount_delta[side] = mount_delta(side)
        for a in list(spec.actuators):
            spec.delete(a)
        self.mj, self.m = mujoco, spec.compile()
        self.d = mujoco.MjData(self.m)
        m = self.m
        rng = np.random.default_rng(0)
        self.bodies: dict[str, dict] = {}   # body -> {"id", "side", "points" (local, in the body frame)}
        seen = set()
        for g in range(m.ngeom):
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            bid = int(m.geom_bodyid[g])
            body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid)
            mid = int(m.geom_dataid[g])
            if (bid, mid) in seen:
                continue
            seen.add((bid, mid))
            va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
            verts = np.array(m.mesh_vert[va:va + vn], float)
            faces = np.array(m.mesh_face[fa:fa + fn], int)
            pts = _sample_surface(verts, faces, spacing, rng)
            # mesh frame -> body frame
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, m.geom_quat[g])
            local = pts @ rot.reshape(3, 3).T + m.geom_pos[g]
            e = self.bodies.setdefault(body, {"id": bid, "side": _side_of(body), "points": []})
            e["points"].append(local)
        for e in self.bodies.values():
            pts = np.vstack(e["points"])
            e["points"] = pts
            e["tree"] = cKDTree(pts)                     # in the body frame: built once
            e["centre"] = pts.mean(0)
            e["radius"] = float(np.linalg.norm(pts - e["centre"], axis=1).max())
            # coarse subset (one point per COARSE_M voxel) for a fast first pass
            keys = np.floor(pts / COARSE_M).astype(np.int64)
            _, first = np.unique(keys, axis=0, return_index=True)
            e["coarse"] = pts[np.sort(first)]
        parent = m.body_parentid
        self._depth_path = {}
        for name, e in self.bodies.items():
            path, b = [], e["id"]
            while b > 0:
                path.append(b)
                b = int(parent[b])
            self._depth_path[name] = path
        self._qadr = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): m.jnt_qposadr[j] for j in range(m.njnt)}
        # Joint zero offsets (rad, per side, J1..J7) added to every arm angle before placing the parts. The
        # hand-eye calibration fits them with the camera extrinsics ("FK uses q + joint_offsets_deg"); a rig
        # backend sets them from its adopted result so the meshes sit where the cameras see the arm.
        self.arm_offsets_rad = {"left": np.zeros(7), "right": np.zeros(7)}
        # The table under each point: z = z0 + sx * x + sy * y (a station's fitted plane; flat when sx = sy = 0).
        # lowest() reports heights over the table under the lowest point, not over one constant height.
        self.table_plane = (0.0, 0.0, 0.0)   # (sx, sy, z0)
        from we_robot.kinematics import Hand

        self.hand_names = {s: Hand(s).names for s in ("left", "right")}
        self._self_pairs = {s: self._pairs_for(s) for s in ("left", "right")}
        # parts mounted against each other (the palm, thumb base and adapters around the flange) touch at any
        # pose: drop the pairs closer than 5 mm with every joint at 0
        self.d.qpos[:] = 0
        self.mj.mj_kinematics(self.m, self.d)
        for s in ("left", "right"):
            self._self_pairs[s] = [(a, b) for a, b in self._self_pairs[s] if self._pair(a, b, 0.005) >= 0.005]

    def tree_distance(self, a: str, b: str) -> int:
        pa, pb = self._depth_path[a], self._depth_path[b]
        common = set(pa) & set(pb)
        return min(pa.index(c) + pb.index(c) for c in common) if common else 99

    def _pairs_for(self, side: str) -> list[tuple[str, str]]:
        names = [n for n, e in self.bodies.items() if e["side"] == side]
        out = []
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                fa, fb = _is_finger(a), _is_finger(b)
                if (fa and fb) or (fa and _is_palm(b)) or (fb and _is_palm(a)):
                    continue
                if self.tree_distance(a, b) >= 3:
                    out.append((a, b))
        return out

    # ── placing the parts ────────────────────────────────────────────────

    def _set(self, arm_rad: dict, hand_rad: dict):
        for side, q in arm_rad.items():
            s = "L" if side == "left" else "R"
            qa = np.asarray(q, float) + self.arm_offsets_rad.get(side, np.zeros(7))
            if getattr(self, "arm_sag", None) is not None:      # the station's droop under gravity (GravitySag)
                qa = qa + self.arm_sag.delta(side, qa)
            for i, v in enumerate(qa, 1):
                self.d.qpos[self._qadr[f"Joint{i}_{s}"]] = float(v)
        for side, q in hand_rad.items():
            for n, v in zip(self.hand_names[side], q):
                self.d.qpos[self._qadr[n]] = float(v)
        self.mj.mj_kinematics(self.m, self.d)

    def _world(self, body: str) -> np.ndarray:
        e = self.bodies[body]
        return e["points"] @ self.d.xmat[e["id"]].reshape(3, 3).T + self.d.xpos[e["id"]]

    def _pose(self, body: str) -> tuple[np.ndarray, np.ndarray]:
        e = self.bodies[body]
        return self.d.xmat[e["id"]].reshape(3, 3), self.d.xpos[e["id"]]

    def _pair(self, a: str, b: str, best: float) -> float:
        """Distance between bodies a and b if below `best`, else inf. A's points go into B's frame and are
        looked up in B's prebuilt tree: bounding spheres, then the coarse subset, then the fine points
        near B."""
        ea, eb = self.bodies[a], self.bodies[b]
        if len(ea["points"]) > len(eb["points"]):
            a, b, ea, eb = b, a, eb, ea
        ra, pa = self._pose(a)
        rb, pb = self._pose(b)
        ca, cb = ra @ ea["centre"] + pa, rb @ eb["centre"] + pb
        if float(np.linalg.norm(ca - cb)) - ea["radius"] - eb["radius"] >= best:
            return np.inf
        r = rb.T @ ra                                   # A frame -> B frame
        t = rb.T @ (pa - pb)
        slack = COARSE_M * 0.9                          # a fine point is within this of a coarse one
        dc, _ = eb["tree"].query(ea["coarse"] @ r.T + t, k=1, distance_upper_bound=best + slack)
        if not np.isfinite(dc).any():
            return np.inf
        near = ea["points"] @ r.T + t
        lo, hi = eb["points"].min(0) - best, eb["points"].max(0) + best
        near = near[np.all((near >= lo) & (near <= hi), axis=1)]
        if not len(near):
            return np.inf
        d, _ = eb["tree"].query(near, k=1, distance_upper_bound=best)
        return float(d.min())

    # ── the four questions ──────────────────────────────────────────────

    def lowest(self, arm_rad: dict, hand_rad: dict) -> dict[str, dict]:
        """Per side: the lowest non-finger part (`part`, `body`, `z` = its height OVER THE TABLE PLANE minus z0's
        offset, see below) and the lowest finger part (`finger` = (body, z)). With `table_plane` (sx, sy, z0) each
        point counts by z - sx*x - sy*y, so `z` is the height the plane's z0 is compared with: z - z0 is the height
        over the table under that point. A flat plane (0, 0, *) gives the plain lowest z."""
        self._set(arm_rad, hand_rad)
        sx, sy, _ = self.table_plane
        out = {s: {"part": None, "body": None, "z": np.inf, "finger": (None, np.inf)} for s in ("left", "right")}
        for body, e in self.bodies.items():
            if e["side"] is None:
                continue
            w = self._world(body)
            z = float((w[:, 2] - sx * w[:, 0] - sy * w[:, 1]).min())
            o = out[e["side"]]
            if _is_finger(body):
                if z < o["finger"][1]:
                    o["finger"] = (body, z)
            elif z < o["z"]:
                o.update(part=part_name(body), body=body, z=z)
        return out

    def raising_turn(self, side: str, arm_rad: dict, hand_rad: dict, body: str, deg: float = 15.0) -> dict | None:
        """For a part that is too low: the turn of the hand about its fingertips (the lowest finger point) that
        raises that part's lowest point most, and by how much (a geometric fact for the refusal report; it holds
        for any posture or task). None when the part is right above or below the fingertips."""
        from scipy.spatial.transform import Rotation

        self._set(arm_rad, hand_rad)
        w = self._world(body)
        p = w[np.argmin(w[:, 2])]
        tips = [self._world(b) for b, e in self.bodies.items() if e["side"] == side and _is_finger(b)]
        if not tips:
            return None
        t = np.vstack(tips)
        pivot = t[np.argmin(t[:, 2])]
        h = p - pivot
        hh = np.array([h[0], h[1], 0.0])
        if np.linalg.norm(hh) < 0.01:
            return None
        a = np.cross(hh, [0, 0, 1.0])
        a /= np.linalg.norm(a)
        rv = a * np.radians(deg)
        rise = float((Rotation.from_rotvec(rv).apply(h) - h)[2])
        return {"rotate_deg": [round(float(v), 1) for v in np.degrees(rv)], "raises_cm": round(rise * 100, 1),
                "part_from_fingertips_cm": round(float(np.linalg.norm(hh)) * 100, 1)}

    def arms_gap(self, arm_rad: dict, hand_rad: dict, cutoff: float = 0.3, pairs: str = "all") -> tuple[float, str, str]:
        """Smallest distance (m) between any part of the left side and any part of the right side.

        `pairs`: "all"; "hand" = pairs with a hand part (palm or finger) on at least one side (a hand against
        the other hand, arm, adapter or camera); "arm" = pairs with no hand part (arm links, adapters, wrist
        camera mounts against each other). Use separate minimum distances for these checks."""
        self._set(arm_rad, hand_rad)
        left = [b for b, e in self.bodies.items() if e["side"] == "left"]
        right = [b for b, e in self.bodies.items() if e["side"] == "right"]
        best = (cutoff, "", "")
        for bl in left:
            for br in right:
                if pairs != "all":
                    with_hand = is_hand_part(bl) or is_hand_part(br)
                    if with_hand != (pairs == "hand"):
                        continue
                dist = self._pair(bl, br, best[0])
                if dist < best[0]:
                    best = (dist, bl, br)
        return best[0], part_name(best[1]), part_name(best[2])

    def self_gap(self, side: str, arm_rad: dict, hand_rad: dict, cutoff: float = 0.1) -> tuple[float, str, str]:
        """Smallest distance (m) between parts of one side at least 3 links apart (see the module doc)."""
        self._set(arm_rad, hand_rad)
        best = (cutoff, "", "")
        for a, b in self._self_pairs[side]:
            dist = self._pair(a, b, best[0])
            if dist < best[0]:
                best = (dist, a, b)
        return best[0], part_name(best[1]), part_name(best[2])

    def object_gap(self, side: str, arm_rad: dict, hand_rad: dict, objects: dict, cutoff: float = 0.3) -> tuple[float, str, str]:
        """Closest signed gap in metres between this side's parts and marked objects. Negative values indicate
        overlap. objects: {name: {"shape": "sphere" |
        "upright_cylinder" | "upright_box", "center": [x, y, z] (the sphere's centre, or the top centre of an
        upright shape standing on the table at table_z), "dims": [r] | [r] | [dx, dy], "table_z": z,
        "role": "obstacle" | "grasp" | "push"}}. Parts of the hand (palm, fingers) are skipped for "push" objects
        (the hand moves them), and for "grasp" objects when `hand_slack_m` is None (closing on it); otherwise a hand
        part counts with `hand_slack_m` of give (an arm moving a hand into the object it will grasp is refused,
        touching it is not)."""
        return self.object_gap_roles(side, arm_rad, hand_rad, objects, cutoff, hand_slack_m=None)

    def object_gap_roles(self, side: str, arm_rad: dict, hand_rad: dict, objects: dict, cutoff: float = 0.3,
                         hand_slack_m: float | None = None) -> tuple[float, str, str]:
        self._set(arm_rad, hand_rad)
        best = (cutoff, "", "")
        for name, o in objects.items():
            c = np.asarray(o["center"], float)
            dims = [float(v) for v in o["dims"]]
            role = o.get("role") or ("grasp" if o.get("hand_may_touch") else "obstacle")
            for body, e in self.bodies.items():
                if e["side"] != side:
                    continue
                slack = 0.0
                if is_hand_part(body) and role != "obstacle":
                    if role == "push" or hand_slack_m is None:
                        continue
                    slack = hand_slack_m
                d = shape_distance(self._world(body), o)
                m = float(d.min()) + slack
                if m < best[0]:
                    best = (m, part_name(body), name)
        return best

    def fixed_gap(self, side: str, arm_rad: dict, hand_rad: dict, cutoff: float = 0.1) -> tuple[float, str, str]:
        """Smallest distance (m) between a side's parts (beyond its first two links) and the fixed body."""
        self._set(arm_rad, hand_rad)
        fixed = [b for b in self.bodies if b in FIXED]
        best = (cutoff, "", "")
        for b, e in self.bodies.items():
            if e["side"] != side or min(self.tree_distance(b, f) for f in fixed) < 4:
                continue
            for f in fixed:
                dist = self._pair(b, f, best[0])
                if dist < best[0]:
                    best = (dist, b, f)
        return best[0], part_name(best[1]), part_name(best[2])


def shape_distance(w: np.ndarray, o: dict) -> np.ndarray:
    """Signed distance (m, negative inside) from points w (N, 3) to a marked object's shape: sphere (centre,
    [r]), upright_cylinder / upright_box standing on the table (top centre, [r] / [dx, dy], table_z)."""
    w = np.atleast_2d(np.asarray(w, float))
    c = np.asarray(o["center"], float)
    dims = [float(v) for v in o["dims"]]
    if o["shape"] == "sphere":
        return np.linalg.norm(w - c, axis=1) - dims[0]
    if o["shape"] == "box":
        # an oriented box (measure_object): centre, axes (rows), full extents
        q = np.abs((w - c) @ np.asarray(o["axes"], float).T) - np.asarray(dims[:3]) / 2
        outside = np.linalg.norm(np.maximum(q, 0), axis=1)
        return np.where(np.all(q <= 0, axis=1), q.max(axis=1), outside)
    top, bottom = c[2], float(o.get("table_z", c[2] - 1.0))
    if o["shape"] == "upright_cylinder":
        out_xy = np.linalg.norm(w[:, :2] - c[:2], axis=1) - dims[0]
    else:
        rel = w[:, :2] - c[:2]
        yaw = np.radians(float(o.get("yaw_deg", 0.0)))
        if yaw:
            cy, sy = np.cos(yaw), np.sin(yaw)
            rel = rel @ np.array([[cy, -sy], [sy, cy]])     # into the box's own axes
        q = np.abs(rel) - np.asarray(dims[:2]) / 2
        out_xy = np.where(np.all(q <= 0, axis=1), q.max(axis=1), np.linalg.norm(np.maximum(q, 0), axis=1))
    out_z = np.maximum(w[:, 2] - top, bottom - w[:, 2])
    return np.where((out_xy <= 0) & (out_z <= 0), np.maximum(out_xy, out_z),
                    np.hypot(np.maximum(out_xy, 0), np.maximum(out_z, 0)))


class _FastArm:
    """One arm's chain from `kin` (URDF tree) precomputed: the TCP pose and the geometric Jacobian from one
    pass (numeric Jacobians through the generic URDF walker made one refused plan take ~30 s)."""

    def __init__(self, kin, side: str):
        names, _ = kin.arm_model
        off = 0 if side == "left" else 7
        index = {n: k for k, n in enumerate(names[off:off + 7])}
        self.off = off
        # the hand-eye calibration's joint zero offsets, when `kin` carries them
        offs = getattr(kin, "offsets_rad", None)
        self.qoff = np.zeros(7) if offs is None else np.asarray(offs, float)[off:off + 7]
        self.sag, self.side = getattr(kin, "sag", None), side
        self.steps = []
        for name in kin.chain(kin.arm_link(side)):
            j = kin.joints[name]
            axis = None
            if j["type"] != "fixed":
                axis = np.asarray(j["axis"], float)
                axis = axis / np.linalg.norm(axis)
            self.steps.append((np.asarray(j["origin"], float), axis, index.get(name)))

    def frames(self, q7):
        """(TCP position, TCP rotation matrix, joint axes 7x3, joint origins 7x3), base frame."""
        q7 = np.asarray(q7, float) + self.qoff
        if self.sag is not None:                                 # the station's droop under gravity (GravitySag)
            q7 = q7 + self.sag.delta(self.side, q7)
        R, t = np.eye(3), np.zeros(3)
        axes, origins = np.zeros((7, 3)), np.zeros((7, 3))
        for origin, axis, k in self.steps:
            t = t + R @ origin[:3, 3]
            R = R @ origin[:3, :3]
            if axis is None:
                continue
            if k is not None:
                axes[k], origins[k] = R @ axis, t
            th = float(q7[k]) if k is not None else 0.0
            c, sn = np.cos(th), np.sin(th)
            x, y, z = axis
            K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            R = R @ (np.eye(3) + sn * K + (1 - c) * (K @ K))
        return R @ TCP_OFFSET + t, R, axes, origins

    def jacobian(self, q7):
        p, R, axes, origins = self.frames(q7)
        jac = np.zeros((6, 7))
        jac[:3] = np.cross(axes, p - origins).T
        jac[3:] = axes.T
        return p, R, jac


_FAST: dict = {}


def _fast(kin, side) -> _FastArm:
    key = (id(kin), side)
    if key not in _FAST:
        _FAST[key] = _FastArm(kin, side)
    return _FAST[key]


def _rotvec(Rm) -> np.ndarray:
    """The rotation vector of a rotation matrix (rad)."""
    return Rotation.from_matrix(Rm).as_rotvec()


def _fk(kin, side, q14):
    fa = _fast(kin, side)
    p, R, _, _ = fa.frames(np.asarray(q14, float)[fa.off:fa.off + 7])
    return p, Rotation.from_matrix(R)


def wrist_max_roll(breakpoints, pitch: float) -> float:
    """The largest |J7| the coupled wrist allows at this J6 (rad): `breakpoints` [(|J6|, max |J7|)] ascending,
    linear between, flat after the last."""
    m = abs(float(pitch))
    for (x0, y0), (x1, y1) in zip(breakpoints, breakpoints[1:]):
        if m <= x1:
            return y0 + (m - x0) / (x1 - x0) * (y1 - y0)
    return float(breakpoints[-1][1])


def predict_arm(kin, side: str, q14: np.ndarray, dp, rot_deg, iters: int = 30, limits=None,
                margin_rad: float = np.radians(1.0), null_gain: float = 0.0, wrist=None, rest=None) -> np.ndarray:
    """14 arm joints after moving `side`'s TCP by dp (base frame, m) and rot_deg (base-frame rotation
    vector, deg), by damped least squares from q14 (rad). `kin` is a robot model.

    `limits` (lo, hi): the side's 7 joint limits (rad). Each iterate is kept `margin_rad` inside them (a
    joint already beyond stays where it is), so the redundant arm solves around a joint at its limit.
    If the target is unreachable, the solution stays within the joint bounds.

    `wrist` (breakpoints rad, margin rad): the coupled J6/J7 envelope |J7| <= f(|J6|) - margin; each iterate's J7
    is projected back into this envelope.
    `rest` (7 rad, 7 weights): the working posture the arm's spare degree of freedom is pulled toward, in the null
    space of the hand pose (so the hand pose is not traded for it); with `null_gain` also a push off the limits."""
    q = np.asarray(q14, float).copy()
    idx = slice(0, 7) if side == "left" else slice(7, 14)
    if limits is not None:
        lo0, hi0 = (np.asarray(v, float) for v in limits)
        start = q[idx].copy()
        lo = np.minimum(lo0 + margin_rad, start)
        hi = np.maximum(hi0 - margin_rad, start)
    if wrist is not None:
        bp, w_margin = wrist
        roll0 = abs(float(q[idx][6]))
        roll_ok0 = roll0 <= wrist_max_roll(bp, q[idx][5]) - w_margin      # a start beyond is not made worse
    fa = _fast(kin, side)
    p0, R0m, _, _ = fa.frames(q[idx])
    p_goal = p0 + np.asarray(dp, float)
    Rg = Rotation.from_rotvec(np.radians(rot_deg)).as_matrix() @ R0m
    r_goal = Rotation.from_matrix(Rg)
    use_null = limits is not None and (null_gain > 0 or rest is not None)
    if use_null:
        mid, half = (lo0 + hi0) / 2, np.maximum((hi0 - lo0) / 2, 1e-3)
    for _ in range(iters):
        p, Rm, jac = fa.jacobian(q[idx])
        e = np.r_[p_goal - p, _rotvec(Rg @ Rm.T)]
        done = np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3
        if done and not use_null:
            break
        jpinv = jac.T @ np.linalg.inv(jac @ jac.T + 1e-3 * np.eye(6))
        step = jpinv @ e
        if use_null:
            # the arm's 7th joint is spare for a 6-D hand pose: spend it on a good posture, not on drifting into a
            # limit. Apply a cubic push away from limits and pull toward the working posture.
            x = (q[idx] - mid) / half
            push = -null_gain * x ** 3 * half
            if rest is not None:
                q_rest, w_rest, g_rest = rest
                push = push + g_rest * np.asarray(w_rest, float) * (np.asarray(q_rest, float) - q[idx])
            null = (np.eye(7) - jpinv @ jac) @ push
            if done and np.abs(null).max() < 1e-4:
                break
            step = step + null
        q[idx] += step
        if limits is not None:
            q[idx] = np.clip(q[idx], lo, hi)
        if wrist is not None:
            j6, j7 = q[idx.start + 5], q[idx.start + 6]
            cap = wrist_max_roll(bp, j6) - w_margin
            if not roll_ok0:
                # a start inside the margin may stay where it is, but never past the wrist's own limit at this J6
                cap = max(cap, min(roll0, wrist_max_roll(bp, j6)))
            if abs(j7) > cap:
                q[idx.start + 6] = np.sign(j7) * max(cap, 0.0)
    if use_null:
        # the damped projection lets the posture pull leak into the hand pose a little: finish on the pose alone
        q = predict_arm(kin, side, q, p_goal - _fk(kin, side, q)[0],
                        np.degrees((r_goal * _fk(kin, side, q)[1].inv()).as_rotvec()), iters=15, limits=limits,
                        margin_rad=margin_rad, null_gain=0.0, wrist=wrist, rest=None)
    return q


def shared() -> BodyClearance:
    """One body model per process, rebuilt if the station's hand mount correction changed since it was built."""
    from we_robot.kinematics import mount_delta

    return _shared(tuple(round(float(v), 6) for s in ("left", "right") for v in mount_delta(s)))


@lru_cache(maxsize=2)
def _shared(_mount_key) -> BodyClearance:
    return BodyClearance()
