"""Object geometry from 3D points.

Two sources, one result: the points of a segmented object (its mask on the ego image + the head camera's depth),
or a few points the model located itself. The result is FACTS ONLY (centre, three axes with their extents, the
quality of the measurement). The model chooses the grasp and orientation.

Keep the largest connected component, filter camera depth by median absolute deviation to remove
background points near edges, and estimate extents from percentiles.
PCA axes are sorted by extent and their signs normalised so the same object gives the same frame.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _components(P: np.ndarray, cell_m: float) -> np.ndarray:
    """Index array of the largest 3D connected component (26-neighbour voxels of cell_m)."""
    cells = np.floor(P / cell_m).astype(np.int64)
    occ: dict[tuple, list[int]] = {}
    for i, c in enumerate(map(tuple, cells)):
        occ.setdefault(c, []).append(i)
    seen: set = set()
    best: list[int] = []
    for start in occ:
        if start in seen:
            continue
        comp, todo = [], [start]
        seen.add(start)
        while todo:
            c = todo.pop()
            comp.extend(occ[c])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nb = (c[0] + dx, c[1] + dy, c[2] + dz)
                        if nb in occ and nb not in seen:
                            seen.add(nb)
                            todo.append(nb)
        if len(comp) > len(best):
            best = comp
    return np.asarray(best, int)


def principal_frame(P: np.ndarray, lo_pct: float = 2.5, hi_pct: float = 97.5) -> dict[str, Any]:
    """Centre, axes (rows: longest, middle, thinnest) and extents of points P (N, 3). Signs: the longest axis
    points +x (else +y), the thinnest axis up (+z, else +x); the middle one completes a right-handed frame."""
    c0 = np.median(P, axis=0)
    _, s, vt = np.linalg.svd(P - c0, full_matrices=False)
    proj = (P - c0) @ vt.T
    lo, hi = np.percentile(proj, lo_pct, axis=0), np.percentile(proj, hi_pct, axis=0)
    # Scale the central percentile spread back to full length for uniformly spaced points.
    ext = (hi - lo) / max(1e-6, (hi_pct - lo_pct) / 100.0)
    order = np.argsort(-ext)
    axes, ext, mid = vt[order], ext[order], ((lo + hi) / 2)[order]
    centre = c0 + mid @ axes
    a0, a2 = axes[0].copy(), axes[2].copy()
    if a0[0] < -1e-9 or (abs(a0[0]) <= 1e-9 and a0[1] < 0):
        a0 = -a0
    if a2[2] < -1e-9 or (abs(a2[2]) <= 1e-9 and a2[0] < 0):
        a2 = -a2
    a1 = np.cross(a2, a0)
    return {"centre": centre, "axes": np.vstack([a0, a1, a2]), "extents": ext}


def from_object_points(P: np.ndarray, zc: np.ndarray, table_z_fn, cell_m: float = 0.006,
                       mad_k: float = 4.0, band_min_m: float = 0.03) -> dict[str, Any]:
    """Geometry of an object's depth points P (base frame) with their camera depths zc. Keeps the largest
    connected component, then the median +- max(band_min_m, mad_k * 1.4826 * MAD) band in camera depth."""
    n0 = len(P)
    if n0 < 30:
        return {"ok": False, "why": f"only {n0} depth points on the object (too small, shiny, dark or hidden)"}
    keep = _components(P, cell_m)
    comp_frac = len(keep) / n0
    P, zc = P[keep], zc[keep]
    med = float(np.median(zc))
    band = max(band_min_m, mad_k * 1.4826 * float(np.median(np.abs(zc - med))))
    inl = np.abs(zc - med) <= band
    inlier_frac = float(inl.mean())
    P = P[inl]
    if len(P) < 30:
        return {"ok": False, "why": "too few consistent depth points after removing the background"}
    f = principal_frame(P)
    h = P[:, 2] - np.array([table_z_fn(x, y) for x, y in P[:, :2]]) if callable(table_z_fn) else P[:, 2] - table_z_fn
    f.update(ok=True, _points=P, points=int(len(P)), component_fraction=round(comp_frac, 2), inlier_fraction=round(inlier_frac, 2),
             top_over_table_m=float(np.percentile(h, 99.5)), bottom_over_table_m=float(np.percentile(h, 2)))
    return f


def from_located_points(P: np.ndarray) -> dict[str, Any]:
    """Axes from a few located points: two give a direction and a length; three or more give the plane through
    them (its normal is the thinnest axis) and the extents of the points within it."""
    P = np.asarray(P, float)
    if len(P) < 2:
        return {"ok": False, "why": "give at least two points"}
    if len(P) == 2:
        d = P[1] - P[0]
        L = float(np.linalg.norm(d))
        if L < 1e-4:
            return {"ok": False, "why": "the two points coincide"}
        u = d / L
        if u[0] < 0 or (abs(u[0]) < 1e-9 and u[1] < 0):
            u = -u
        return {"ok": True, "centre": (P[0] + P[1]) / 2, "axis": u, "length_m": L}
    f = principal_frame(P, 0.0, 100.0)
    f["ok"] = True
    return f


def describe(f: dict[str, Any]) -> dict[str, Any]:
    """The model-facing facts of a principal frame."""
    names = ("longest", "middle", "thinnest")
    out = {"centre": [round(float(v), 3) for v in f["centre"]]}
    for n, a, e in zip(names, f["axes"], f["extents"]):
        out[f"{n}_axis"] = [round(float(v), 2) for v in a]
        out[f"{n}_extent_m"] = round(float(e), 3)
    return out


def open_top(P: np.ndarray, h: np.ndarray) -> dict[str, Any] | None:
    """An open container (bowl, basket, cup): the top band is a rim and the points inside the rim circle are
    clearly lower. Returns the rim centre and radius and the inside floor height, or None."""
    top = float(np.percentile(h, 98))
    rim = P[h > top - 0.012][:, :2]
    if len(rim) < 30:
        return None
    A = np.c_[2 * rim, np.ones(len(rim))]
    cx, cy, k = np.linalg.lstsq(A, (rim ** 2).sum(1), rcond=None)[0]
    r = float(np.sqrt(max(k + cx * cx + cy * cy, 0.0)))
    inside = np.linalg.norm(P[:, :2] - [cx, cy], axis=1) < 0.6 * r
    # a rim is a ring: the top points lie near the circle (a flat top with slots, like a toaster's, fills it)
    ring = float(np.median(np.abs(np.linalg.norm(rim - [cx, cy], axis=1) - r))) < 0.2 * r
    if not (ring and 0.02 < r < 0.4 and inside.sum() >= 20 and np.median(h[inside]) < top - 0.02):
        return None
    return {"rim_centre": [float(cx), float(cy)], "rim_radius_m": r, "inside_floor_over_table_m": float(np.percentile(h[inside], 10))}


def upright_frame(P: np.ndarray, h: np.ndarray) -> dict[str, Any]:
    """For an object standing on the table: the vertical is one axis, the other two come from the footprint
    (horizontal PCA of the points' x-y, percentile extents), the height from the table to its top. A single view
    sees one or two sides of a box; a free 3D PCA of that L-shaped surface tilts the axes."""
    xy = P[:, :2]
    c0 = np.median(xy, axis=0)
    # Estimate orientation from the top face to avoid bias from the front face. Use all points for dimensions.
    top_face = xy[h > float(np.percentile(h, 99.5)) - 0.01]
    src = top_face if len(top_face) >= 200 else xy
    _, _, vt = np.linalg.svd(src - np.median(src, axis=0), full_matrices=False)
    proj = (xy - c0) @ vt.T
    lo, hi = np.percentile(proj, 2.5, axis=0), np.percentile(proj, 97.5, axis=0)
    ext = (hi - lo) / 0.95          # as in principal_frame
    order = np.argsort(-ext)
    a = vt[order]
    ext, mid = ext[order], ((lo + hi) / 2)[order]
    cxy = c0 + mid @ a
    a0 = a[0] if (a[0][0] > 1e-9 or (abs(a[0][0]) <= 1e-9 and a[0][1] > 0)) else -a[0]
    a1 = np.array([-a0[1], a0[0]])
    top = float(np.percentile(h, 99.5))   # a cap or a handle is a small share of the points (bottle 197 vs 208 mm)
    return {"footprint_centre": cxy, "long_axis": np.r_[a0, 0.0], "short_axis": np.r_[a1, 0.0],
            "long_extent_m": float(ext[0]), "short_extent_m": float(ext[1]), "height_m": top,
            "yaw_deg": float(np.degrees(np.arctan2(a0[1], a0[0])))}
