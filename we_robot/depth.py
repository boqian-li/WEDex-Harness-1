"""The head camera's depth (D455) in the robot base frame (common layer: observation).

The D455 provides Z16 depth alongside the colour stream. Read the intrinsics, unit and depth-to-colour
transform from ego_depth.json. Combine these with the colour camera's hand-eye transform to map pixels into
the base frame.

    cam = EgoDepth(station_dir, T_world_colour_optical)
    pts = cam.points()                    # (N, 3) base frame, metres
    p = cam.point_at(colour_K, colour_dist, pixel)   # the 3D point under a colour pixel
    obj = cam.object_at(colour_K, colour_dist, pixel, table_z_fn)   # the object under it, measured
"""

from __future__ import annotations

import glob
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


_NODE: list[str] = []


def depth_node() -> str:
    """Select the RealSense depth node by Z16 support. Device enumeration can change the interface names."""
    if _NODE and _has_z16(_NODE[0]):
        return _NODE[0]
    names = sorted(glob.glob("/sys/class/video4linux/video*/name"), key=lambda p: int(Path(p).parent.name[5:] or 0))
    for n in names:
        try:
            if "RealSense" not in Path(n).read_text():
                continue
        except OSError:
            continue
        dev = f"/dev/{Path(n).parent.name}"
        if _has_z16(dev):
            _NODE[:] = [dev]
            return dev
    raise RuntimeError("no RealSense node streams Z16 depth")


def _has_z16(dev: str) -> bool:
    try:
        r = subprocess.run(["v4l2-ctl", "-d", dev, "--list-formats"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "'Z16 '" in r.stdout


class EgoDepth:
    def __init__(self, station_dir: Path, T_world_colour: np.ndarray, frames: int = 5):
        doc = json.loads((Path(station_dir) / "ego_depth.json").read_text())
        self.w, self.h, self.fps = int(doc["width"]), int(doc["height"]), int(doc.get("fps", 30))
        self.K = np.asarray(doc["K"], float)
        # Device unit times the fitted depth correction.
        self.scale = float(doc["depth_scale_m"]) * float(doc.get("depth_correction_scale", 1.0))
        # librealsense extrinsics: rotation COLUMN-major
        r = np.asarray(doc["depth_to_color"]["rotation"], float).reshape(3, 3).T
        t = np.asarray(doc["depth_to_color"]["translation"], float)
        self.T_colour_depth = np.eye(4)
        self.T_colour_depth[:3, :3], self.T_colour_depth[:3, 3] = r, t
        self.T_world_colour = np.asarray(T_world_colour, float)
        self.frames = frames
        self._depth: np.ndarray | None = None
        # The robot seen by the camera is not an object: base-frame points of the robot's surface (CAD, at the
        # measured joints). Drop depth points within `self_margin_m` of the robot.
        self.robot_points: np.ndarray | None = None
        self.self_margin_m = 0.025
        # Optional groups of (points, margin_m) allow more room for forearm cables while preserving objects near the fingers.
        self.robot_groups: list | None = None
        # the robot's outline: points within outline_px (full-resolution pixels) of a dropped robot pixel in the image
        # AND within outline_m of the robot are dropped too. A 3D bound removes glove edges while keeping objects that are only close in the image.
        self.outline_px = 10
        self.outline_m = 0.045
        # Use the group margin plus outline_extra_m for groups with a wider margin.
        self.outline_extra_m = 0.02
        # what hangs off the arm links: above-table depth that is continuous in the image with dropped arm-link
        # pixels and lies entirely within attach_m of the arm links.
        # Needs `table_z` (the table height, base frame) and the group names; something the arm merely passes over
        # is not continuous with it in depth, and anything reaching further than attach_m stays.
        self.attach_m = 0.15
        self.attach_link_m = 0.015
        self.table_z: float | None = None
        self.robot_group_names: list[str] | None = None
        self.attached_dropped = 0

    # ── capture ───────────────────────────────────────────────────────────

    def grab(self) -> np.ndarray:
        """A depth image (m), the per-pixel median of a few frames (0 = no depth). Read-only."""
        with tempfile.NamedTemporaryFile(suffix=".raw") as f:
            n = self.frames + 2
            subprocess.run(["v4l2-ctl", "-d", depth_node(), f"--set-fmt-video=width={self.w},height={self.h},pixelformat=Z16 ",
                            f"--set-parm={self.fps}", "--stream-mmap", f"--stream-count={n}", f"--stream-to={f.name}"],
                           check=True, capture_output=True, timeout=15)
            raw = np.fromfile(f.name, dtype=np.uint16)
        k = self.w * self.h
        # Validate frame count and dimensions before combining depth samples.
        if len(raw) % k or len(raw) // k < 3:
            raise RuntimeError(f"depth grab returned {len(raw)} values, not a whole number of {self.w}x{self.h} frames "
                               f"(at least 3); no depth this time")
        stack = raw.reshape(-1, self.h, self.w)[2:].astype(float)   # the first two settle
        stack[stack == 0] = np.nan
        with np.errstate(all="ignore"):
            d = np.nanmedian(stack, axis=0) * self.scale
        self._depth = np.nan_to_num(d, nan=0.0)
        return self._depth

    def depth(self) -> np.ndarray:
        return self._depth if self._depth is not None else self.grab()

    # ── geometry ──────────────────────────────────────────────────────────

    def points(self, step: int = 2, max_range_m: float = 2.0) -> np.ndarray:
        """Base-frame points of the depth image (every `step`-th pixel), metres."""
        d = self.depth()[::step, ::step]
        v, u = np.mgrid[0:self.h:step, 0:self.w:step]
        ok = (d > 0.1) & (d < max_range_m)
        z = d[ok]
        x = (u[ok] - self.K[0, 2]) / self.K[0, 0] * z
        y = (v[ok] - self.K[1, 2]) / self.K[1, 1] * z
        p = np.c_[x, y, z, np.ones_like(z)]
        w = (self.T_world_colour @ self.T_colour_depth @ p.T).T[:, :3]
        groups = self.robot_groups if self.robot_groups else (
            [(self.robot_points, self.self_margin_m)] if self.robot_points is not None else [])
        if groups and len(w):
            from scipy.spatial import cKDTree

            if getattr(self, "_robot_trees_for", None) is not groups:
                self._robot_trees = [cKDTree(g) if len(g) else None for g, _ in groups]
                self._robot_trees_for = groups
            keep = np.ones(len(w), bool)
            grp = np.full(len(w), -1, np.int16)              # the group that dropped each point
            for k, ((g, margin), tree) in enumerate(zip(groups, self._robot_trees)):
                if tree is None:
                    continue
                lo, hi = g.min(0) - margin, g.max(0) + margin
                cand = keep & np.all((w >= lo) & (w <= hi), axis=1)
                if cand.any():
                    dd, _ = tree.query(w[cand], k=1, distance_upper_bound=margin)
                    hit = np.flatnonzero(cand)[np.isfinite(dd)]
                    keep[hit] = False
                    grp[hit] = k
            pos = np.flatnonzero(ok.ravel())                   # grid positions of w, in order
            if self.outline_px > 0 and (~keep).any() and keep.any():
                import cv2

                rob = np.ones(d.shape, np.uint8)
                rob.ravel()[pos[~keep]] = 0
                dt = cv2.distanceTransform(rob, cv2.DIST_L2, 3).ravel()[pos]
                cand = keep & (dt <= self.outline_px / step)
                if cand.any():
                    ci = np.flatnonzero(cand)
                    for k, ((g, margin), tree) in enumerate(zip(groups, self._robot_trees)):
                        if tree is not None:
                            reach = max(self.outline_m, margin + getattr(self, "outline_extra_m", 0.0))
                            dd, _ = tree.query(w[ci], k=1, distance_upper_bound=reach)
                            hit = ci[np.isfinite(dd) & (grp[ci] < 0)]
                            grp[hit] = k
                    keep[ci[grp[ci] >= 0]] = False
            self.attached_dropped = 0
            names = getattr(self, "robot_group_names", None) or []
            table_z = getattr(self, "table_z", None)
            if (getattr(self, "attach_m", 0) > 0 and table_z is not None and "arm" in names and len(names) == len(groups)
                    and keep.any()):
                k_arm = names.index("arm")
                gone = self._hanging_off(d.shape, pos, w, keep, grp == k_arm, self._robot_trees[k_arm])
                self.attached_dropped = int(gone.sum())
                keep &= ~gone
            w = w[keep]
        return w

    def _hanging_off(self, shape, pos, w, keep, arm_px, arm_tree) -> np.ndarray:
        """Kept above-table points in image components that are depth-continuous with dropped arm-link points and
        lie, every one of them, within attach_m of the arm links (cables hanging off the arm)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        out = np.zeros(len(w), bool)
        if arm_tree is None or not arm_px.any():
            return out
        H, W = shape
        grid = np.full(H * W, -1, np.int64)
        grid[pos] = np.arange(len(w))
        grid = grid.reshape(H, W)
        cand = keep & (w[:, 2] - self.table_z > 0.02)
        if not cand.any():
            return out
        ea, eb = [], []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = grid[0:H - dy, max(0, -dx):W - max(0, dx)]
            b = grid[dy:H, max(0, dx):W + min(0, dx)]
            m = (a >= 0) & (b >= 0)
            a, b = a[m], b[m]
            close = np.linalg.norm(w[a] - w[b], axis=1) < getattr(self, "attach_link_m", 0.015)
            ea.append(a[close])
            eb.append(b[close])
        a, b = np.concatenate(ea), np.concatenate(eb)
        cc = cand[a] & cand[b]
        n = len(w)
        g = coo_matrix((np.ones(int(cc.sum()), np.int8), (a[cc], b[cc])), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        seed = (cand[a] & arm_px[b]) | (cand[b] & arm_px[a])
        seeds = np.unique(np.where(cand[a], lab[a], lab[b])[seed])
        if not len(seeds):
            return out
        for c in seeds:
            idx = np.flatnonzero(cand & (lab == c))
            dd, _ = arm_tree.query(w[idx], k=1, distance_upper_bound=self.attach_m)
            if np.isfinite(dd).all():
                out[idx] = True
        return out

    def _colour_pixels(self, pts_world: np.ndarray, K, dist) -> np.ndarray:
        import cv2

        T = np.linalg.inv(self.T_world_colour)
        pc = pts_world @ T[:3, :3].T + T[:3, 3]
        uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(K, float), np.asarray(dist, float))
        return uv.reshape(-1, 2), pc[:, 2]

    def colour_pixels_cached(self, K, dist) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(points, colour pixels, camera depths) of this depth frame (every pixel), computed once per frame and
        colour calibration ( a scene scan measures many masks against one frame)."""
        key = (np.asarray(K, float).tobytes(), np.asarray(dist, float).tobytes(), id(self._depth))
        if getattr(self, "_pix_key", None) != key:
            pts = self.points(step=1)
            uv, zc = self._colour_pixels(pts, K, dist)
            self._pix_cache, self._pix_key = (pts, uv, zc), key
        return self._pix_cache

    def point_at(self, K, dist, pixel, radius_px: float = 4.0) -> tuple[np.ndarray | None, int]:
        """The base-frame point under a colour-image pixel: the depth points that project within radius_px of
        it, nearest-to-the-camera cluster, median. Returns (point or None, how many depth points supported it)."""
        pts = self.points(step=1)
        uv, zc = self._colour_pixels(pts, K, dist)
        near = np.linalg.norm(uv - np.asarray(pixel, float), axis=1) < radius_px
        self.last_robot_hidden = 0
        self.last_edge = 0.0
        if near.sum() < 3:
            if self.robot_points is not None or self.robot_groups:   # was the robot there? (its points were dropped)
                keep, keep_g = self.robot_points, self.robot_groups
                self.robot_points, self.robot_groups = None, None
                try:
                    allp = self.points(step=1)
                    uva, _ = self._colour_pixels(allp, K, dist)
                    self.last_robot_hidden = int((np.linalg.norm(uva - np.asarray(pixel, float), axis=1) < radius_px).sum())
                finally:
                    self.robot_points, self.robot_groups = keep, keep_g
            return None, int(near.sum())
        z = zc[near]
        front = z < np.min(z) + 0.01          # the surface the pixel sees, not what is behind its edge
        # an edge: the depth under the pixel jumps by more than 1 cm (part on the object, part behind it); the
        # front surface can be a thin rim and the median may lie between the surfaces.
        self.last_edge = float(1.0 - front.mean()) if front.mean() < 0.85 else 0.0
        return np.median(pts[near][front], axis=0), int(front.sum())

    def points_in_mask(self, K, dist, mask: np.ndarray, table_z_fn=None, above_m: float = 0.004) -> dict:
        """The base-frame depth points whose colour-image pixel lies in `mask` (H x W bool, colour image size),
        robot points left out, table points left out when table_z_fn is given; with their camera depths and how
        much of the mask had depth (coverage)."""
        pts, uv, zc = self.colour_pixels_cached(K, dist)
        H, W = mask.shape
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (zc > 0)
        hit = np.zeros(len(pts), bool)
        hit[inside] = mask[v[inside], u[inside]]
        area = int(mask.sum())
        covered = len({(a, b) for a, b in zip(u[hit], v[hit])})
        P, Z = pts[hit], zc[hit]
        covered_kept = covered
        if table_z_fn is not None and len(P):
            h = P[:, 2] - np.array([table_z_fn(x, y) for x, y in P[:, :2]])
            up = h > above_m
            P, Z = P[up], Z[up]
            covered_kept = len({(a, b) for a, b in zip(u[hit][up], v[hit][up])})
        # depth is 1280x720 or less and sparser than colour: coverage is relative to the depth pixel density
        density = min(1.0, (self.w * self.h) / float(H * W))
        # coverage_above counts only depth points above the table cut. This matters for thin objects.
        return {"points": P, "zc": Z, "mask_area_px": area,
                "coverage": round(min(1.0, covered / max(1.0, area * density)), 2),
                "coverage_above": round(min(1.0, covered_kept / max(1.0, area * density)), 2)}

    def object_at(self, K, dist, pixel, table_z_fn, above_m: float = 0.008, reach_m: float = 0.25,
                  cell_m: float = 0.004) -> dict | None:
        """Measure the object under a colour pixel: the connected cluster of depth points standing above the
        table around that point (grid flood fill in x-y over points higher than above_m), and its upright
        shape: top height, centre, a cylinder radius and an oriented box (x-y size and yaw). The depth camera
        sees only the surfaces facing it, so sizes are measured on the visible side (good to ~1 cm)."""
        seed, n = self.point_at(K, dist, pixel)
        if seed is None:
            return None
        pts = self.points(step=1)
        h = pts[:, 2] - np.array([table_z_fn(x, y) for x, y in pts[:, :2]]) if callable(table_z_fn) else pts[:, 2] - table_z_fn
        sel = (h > above_m) & (np.linalg.norm(pts[:, :2] - seed[:2], axis=1) < reach_m)
        P, H = pts[sel], h[sel]
        if len(P) < 20:
            return None
        cells = np.floor(P[:, :2] / cell_m).astype(np.int64)
        occ = {}
        for i, c in enumerate(map(tuple, cells)):
            occ.setdefault(c, []).append(i)
        start = tuple(np.floor(seed[:2] / cell_m).astype(np.int64))
        if start not in occ:   # the seed may be on a side face: take the nearest occupied cell
            keys = np.array(list(occ))
            start = tuple(keys[np.argmin(np.linalg.norm(keys - np.asarray(start), axis=1))])
        seen, todo = {start}, [start]
        while todo:
            cx, cy = todo.pop()
            for dx in (-2, -1, 0, 1, 2):          # bridge one-cell holes (depth gaps on edges)
                for dy in (-2, -1, 0, 1, 2):
                    nb = (cx + dx, cy + dy)
                    if nb in occ and nb not in seen:
                        seen.add(nb)
                        todo.append(nb)
        idx = np.concatenate([occ[c] for c in seen])
        O, OH = P[idx], H[idx]
        top_h = float(np.percentile(OH, 98))
        xy = O[:, :2]
        # the camera sees the object's top and the side facing it: the centre is taken from the top (seen whole
        # from above, e.g. a bottle cap or a box lid), not from all points (biased toward the camera)
        top = xy[OH > top_h - 0.01]
        c_top = np.median(top, axis=0) if len(top) >= 5 else xy.mean(axis=0)
        c = xy.mean(axis=0)
        # oriented box on the footprint (PCA), and the radius of a circle around the centre
        u, s, vt = np.linalg.svd(xy - c, full_matrices=False)
        proj = (xy - c) @ vt.T
        lo, hi = np.percentile(proj, 2, axis=0), np.percentile(proj, 98, axis=0)
        centre = c + ((lo + hi) / 2) @ vt
        size = hi - lo
        yaw = float(np.degrees(np.arctan2(vt[0, 1], vt[0, 0])))
        # radius: a circle through the visible side, centred on the top centre's axis
        radius = float(np.percentile(np.linalg.norm(xy - c_top, axis=1), 90))
        # An open container (bowl, basket, cup): its top is a rim, and the camera sees the far rim and the inside
        # more than the near rim, so the median is biased toward the far side. Fit a circle for the centre and radius. Treat it as an open container when the points
        # inside that circle are clearly lower than the rim.
        open_top, inside_floor = False, None
        rim = xy[OH > top_h - 0.012]
        if len(rim) >= 30:
            A = np.c_[2 * rim, np.ones(len(rim))]
            cx, cy, k = np.linalg.lstsq(A, (rim ** 2).sum(1), rcond=None)[0]
            r_fit = float(np.sqrt(max(k + cx * cx + cy * cy, 0.0)))
            c_fit = np.array([cx, cy])
            inside = np.linalg.norm(xy - c_fit, axis=1) < 0.6 * r_fit
            if 0.02 < r_fit < 0.4 and inside.sum() >= 20 and np.median(OH[inside]) < top_h - 0.02 \
                    and np.linalg.norm(c_fit - centre) < r_fit:
                open_top, inside_floor = True, float(np.percentile(OH[inside], 10))
                c_top, radius = c_fit, r_fit
        tz = table_z_fn(*c_top) if callable(table_z_fn) else table_z_fn
        return {"top_centre": [float(c_top[0]), float(c_top[1]), float(tz + top_h)], "height_m": top_h,
                "footprint_m": [float(size[0]), float(size[1])], "footprint_centre": [float(centre[0]), float(centre[1])],
                "yaw_deg": yaw, "radius_m": radius, "open_top": open_top,
                **({"inside_floor_height_m": inside_floor} if open_top else {}),
                "points": int(len(O)), "seed": [float(v) for v in seed]}
