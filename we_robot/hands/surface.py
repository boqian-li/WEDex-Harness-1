"""Local hand surface samples and fingertip pad directions at runtime."""
from __future__ import annotations

import numpy as np

from we_robot.kinematics import FINGERS, Hand

_SURF_CACHE: dict = {}


def pad_normal(hand: Hand, q, finger: str) -> np.ndarray:
    """Direction the fingertip moves when its last joint flexes: the pad side."""
    j = FINGERS.index(finger) * 4 + 3
    a = hand.tips(q)[finger]
    q2 = np.array(q, float)
    q2[j] += 1e-3
    n = hand.tips(q2)[finger] - a
    return n / np.linalg.norm(n)


def _link_surface(hand: Hand, link: str, spacing_m: float = 0.0012):
    """Surface samples of a link's CAD mesh in the link frame: points and outward unit normals (triangle
    normals, oriented away from the mesh centroid). From the same MuJoCo model the whole-body check uses."""
    key = (hand.side, link, spacing_m)
    if key in _SURF_CACHE:
        return _SURF_CACHE[key]
    import mujoco

    from we_robot.body import shared

    b = shared()
    m = b.m
    bid = b.bodies[link]["id"]
    P, N = [], []
    rng = np.random.default_rng(0)
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi]) != bid or m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = int(m.geom_dataid[gi])
        va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        v = np.array(m.mesh_vert[va:va + vn], float)
        f = np.array(m.mesh_face[fa:fa + fn], int)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[gi])
        v = v @ rot.reshape(3, 3).T + m.geom_pos[gi]
        tri = v[f]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = 0.5 * np.linalg.norm(nrm, axis=1)
        ok = area > 1e-12
        tri, nrm, area = tri[ok], nrm[ok], area[ok]
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        cen = tri.mean(1)
        flip = ((cen - v.mean(0)) * nrm).sum(1) < 0
        nrm[flip] *= -1
        n = int(np.ceil(area.sum() / spacing_m ** 2))
        idx = rng.choice(len(tri), size=n, p=area / area.sum())
        u, w = rng.random(n), rng.random(n)
        sw = u + w > 1
        u[sw], w[sw] = 1 - u[sw], 1 - w[sw]
        t = tri[idx]
        P.append(t[:, 0] + (t[:, 1] - t[:, 0]) * u[:, None] + (t[:, 2] - t[:, 0]) * w[:, None])
        N.append(nrm[idx])
    out = (np.vstack(P), np.vstack(N))
    _SURF_CACHE[key] = out
    return out
