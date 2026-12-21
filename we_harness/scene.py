"""Map the head camera's view and estimate clearance along a planned motion.

Harness-owned perception. FACTS ONLY: nothing here refuses a motion. Objects are
information for the model; the hard checks (table, the robot against itself, the two arms, joints, the station
envelope) stay in the backend.

HeightMap: the work area (the station envelope's TCP box plus a margin) as a 2.5 mm grid. Each update takes the
head camera's depth (the robot's own points already left out) and keeps, per cell, only what the camera SAW:

  * a surface h over the table (seen at decision N). What is BELOW a seen surface is not seen: a held object, an
    overhang or a handle look the same as a solid block from above, and the reports say so;
  * the table (a surface under 5 mm);
  * nothing: the camera does not see the cell now. Something up to `hide` (the lowest height at which the camera
    sees the empty space over the cell) may stand there, or nothing.

Cells the camera does not see now keep the surface they had when last seen (with that decision number). Cells
carry the id of the measured object they belong to (scan_scene / measure_object); a cell whose surface changes by
more than 1 cm drops its id.

Clearance: for a planned motion given as rows of moving point sets (robot parts, and objects the model ASSUMES
move with a hand), the closest approach to every thing in the map, as signed distances (negative = into it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

TABLE_EPS_M = 0.005        # a seen surface lower than this is the table
CHANGE_M = 0.01            # a surface change over 1 cm is reported
CHANGE_MIN_AREA_M2 = 0.0002   # ... over at least 2 cm2 (smaller is depth noise)
ROBOT_NEAR_M = 0.03        # cells this close (xy) to the robot are not judged for changes (its own motion moves them)
REPORT_M = 0.03            # list what comes within 3 cm, and everything entered

HEADER = ("These distances are information with errors: usually about 1 cm (the camera-to-arm calibration, depth "
          "noise, the 2.5 mm map), and a measurement holds only the side the head camera sees. Whether to touch "
          "something and how to move are your decisions. Any motion or contact can move objects; a measurement "
          "made before it may have become invalid and changed, so measure again when it matters.")


@dataclass
class Thing:
    key: str                     # "id:3", "unnamed:<k>", "unseen"
    words: str                   # how a report names it
    tops: np.ndarray             # (nx, ny) column top over the table (0 = not part of it), within the crop
    tree: cKDTree | None = None
    kind: str = "object"         # object | unnamed | unseen
    where: Any = None


class HeightMap:
    HMAX_M = 0.45

    def __init__(self, x0: float, x1: float, y0: float, y1: float, res: float = 0.0025):
        self.x0, self.y0, self.res = float(x0), float(y0), float(res)
        self.nx, self.ny = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
        self.xc = self.x0 + (np.arange(self.nx) + 0.5) * res
        self.yc = self.y0 + (np.arange(self.ny) + 0.5) * res
        shp = (self.nx, self.ny)
        self.top = np.full(shp, np.nan, np.float32)      # last seen surface over the table (0 = table), nan = never seen
        self.seen_at = np.full(shp, -1, np.int32)
        self.visible = np.zeros(shp, bool)               # seen in the latest update
        self.hide = np.zeros(shp, np.float32)            # not visible now: something up to this height may be there
        self.label = np.zeros(shp, np.int32)             # measured object id (0 = none)
        self.label_top = np.full(shp, np.nan, np.float32)
        self.decision = -1
        self.changes: list[dict[str, Any]] = []
        self._robot_obs: np.ndarray | None = None
        self._robot_tree: cKDTree | None = None
        self._robot_near_prev = np.zeros(shp, bool)
        self.in_view: np.ndarray | None = None          # cells the head camera can see at all (table level in its image)

    @classmethod
    def for_envelope(cls, env: dict | None, margin: float = 0.08, res: float = 0.0025) -> "HeightMap":
        """The station envelope's TCP box (the work area: where the hands can go) plus `margin` (fingers and held
        things reach past the TCP)."""
        lo = (env or {}).get("box_min") or [0.2, -0.55, 0.0]
        hi = (env or {}).get("box_max") or [0.85, 0.55, 1.0]
        return cls(lo[0] - margin, hi[0] + margin, lo[1] - margin, hi[1] + margin, res)

    # ── cells ────────────────────────────────────────────────────────────

    def cells_of(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xy = np.atleast_2d(xy)
        i = np.floor((xy[:, 0] - self.x0) / self.res).astype(int)
        j = np.floor((xy[:, 1] - self.y0) / self.res).astype(int)
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.ny)
        return i, j, ok

    def _robot_footprint(self, robot_pts: np.ndarray | None, table_fn) -> np.ndarray:
        m = np.zeros((self.nx, self.ny), bool)
        if robot_pts is None or not len(robot_pts):
            return m
        h = robot_pts[:, 2] - table_fn(robot_pts[:, 0], robot_pts[:, 1])
        p = robot_pts[h < self.HMAX_M]
        i, j, ok = self.cells_of(p[:, :2])
        m[i[ok], j[ok]] = True
        return ndimage.binary_dilation(m, iterations=max(1, int(round(ROBOT_NEAR_M / self.res))))

    # ── update from a depth frame ─────────────────────────────────────────

    def update(self, dep, table_fn: Callable, decision: int, robot_pts: np.ndarray | None = None) -> None:
        """`dep`: an EgoDepth (robot_points set, so the robot's own points are left out). `table_fn(x, y)` the
        table height (vectorised). `robot_pts`: the robot's surface now (base frame)."""
        if self.in_view is None:
            self.in_view = self._in_view(dep, table_fn)
        P = dep.points(step=1)
        new = np.full((self.nx, self.ny), -np.inf)
        if len(P):
            h = P[:, 2] - table_fn(P[:, 0], P[:, 1])
            keep = (h > -0.02) & (h < self.HMAX_M)
            i, j, ok = self.cells_of(P[keep, :2])
            hh = np.maximum(h[keep][ok], 0.0)
            np.maximum.at(new, (i[ok], j[ok]), hh)
        seen = np.isfinite(new)
        # Distant depth samples can land several cells apart. A cell with no point but at least 6 seen cells within 5 mm
        # takes the highest of them (the conservative side); a real shadow behind an object is much wider and stays
        # not seen.
        k = 5
        hi = ndimage.maximum_filter(np.where(seen, new, -np.inf), size=k, mode="constant", cval=-np.inf)
        cnt = ndimage.uniform_filter(seen.astype(float), size=k, mode="constant") * k * k
        gap = ~seen & (cnt >= 6) & np.isfinite(hi)
        new = np.where(gap, hi, new)
        seen = seen | gap
        new = np.where(seen, np.where(new < TABLE_EPS_M, 0.0, new), np.nan)
        near_now = self._robot_footprint(robot_pts, table_fn)
        self.changes = self._changes(new, seen, near_now | self._robot_near_prev)
        self._robot_near_prev = near_now
        self.top[seen] = new[seen]
        self.seen_at[seen] = decision
        drop = (self.label > 0) & seen & (np.abs(self.top - self.label_top) > CHANGE_M)
        self.label[drop] = 0
        self.visible = seen
        self.hide = self._hidden(dep, table_fn, ~seen)
        if robot_pts is not None and len(robot_pts):
            # under the robot: what hides the space is the robot, whose shape is known; the hidden space ends
            # 1 cm under its lowest surface over that cell
            h = robot_pts[:, 2] - table_fn(robot_pts[:, 0], robot_pts[:, 1])
            i, j, ok = self.cells_of(robot_pts[:, :2])
            bottom = np.full((self.nx, self.ny), np.inf)
            np.minimum.at(bottom, (i[ok], j[ok]), h[ok])
            under = np.isfinite(bottom) & ~seen
            self.hide[under] = np.minimum(self.hide[under], np.maximum(bottom[under] - 0.01, 0.0))
            self._robot_obs = robot_pts
            self._robot_tree = None
        self.decision = decision

    def _in_view(self, dep, table_fn) -> np.ndarray:
        """Cells whose table point lies inside the depth image: the rest (e.g. the strip next to the robot under
        the head camera) the camera never sees, which is a fixed fact, not something hidden now."""
        X, Y = np.meshgrid(self.xc, self.yc, indexing="ij")
        p = np.c_[X.ravel(), Y.ravel(), np.broadcast_to(table_fn(X.ravel(), Y.ravel()), X.size)]
        T = np.linalg.inv(dep.T_world_colour @ dep.T_colour_depth)
        pc = p @ T[:3, :3].T + T[:3, 3]
        z = np.maximum(pc[:, 2], 1e-9)
        u = dep.K[0, 0] * pc[:, 0] / z + dep.K[0, 2]
        v = dep.K[1, 1] * pc[:, 1] / z + dep.K[1, 2]
        ok = (pc[:, 2] > 0.05) & (u >= 0) & (u < dep.w) & (v >= 0) & (v < dep.h)
        return ok.reshape(self.nx, self.ny)

    def _hidden(self, dep, table_fn, cells: np.ndarray) -> np.ndarray:
        """For each cell in `cells`: the lowest height (1 cm levels) at which the depth camera sees EMPTY space
        over the cell (its ray reaches past that point by more than 1 cm); HMAX when it never does."""
        out = np.zeros((self.nx, self.ny), np.float32)
        ii, jj = np.nonzero(cells)
        if not len(ii):
            return out
        D = dep.depth()
        T = np.linalg.inv(dep.T_world_colour @ dep.T_colour_depth)
        K = dep.K
        x, y = self.xc[ii], self.yc[jj]
        t0 = table_fn(x, y)
        hide = np.full(len(ii), self.HMAX_M, np.float32)
        todo = np.ones(len(ii), bool)
        for z in np.arange(0.0, self.HMAX_M, 0.01):
            if not todo.any():
                break
            k = np.nonzero(todo)[0]
            p = np.c_[x[k], y[k], t0[k] + z] if np.ndim(t0) else np.c_[x[k], y[k], np.full(len(k), t0 + z)]
            pc = p @ T[:3, :3].T + T[:3, 3]
            front = pc[:, 2] > 0.05
            u = np.full(len(k), -1)
            v = np.full(len(k), -1)
            u[front] = np.round(K[0, 0] * pc[front, 0] / pc[front, 2] + K[0, 2]).astype(int)
            v[front] = np.round(K[1, 1] * pc[front, 1] / pc[front, 2] + K[1, 2]).astype(int)
            inside = front & (u >= 0) & (u < D.shape[1]) & (v >= 0) & (v < D.shape[0])
            d = np.zeros(len(k))
            d[inside] = D[v[inside], u[inside]]
            # the depth image holds z along the optical axis: the ray to this pixel reaches past the point (by
            # more than 1 cm), so the point is seen empty
            empty = inside & (d > 0) & (pc[:, 2] < d - 0.01)
            hide[k[empty]] = z
            todo[k[empty]] = False
        out[ii, jj] = hide
        return out

    def _changes(self, new: np.ndarray, seen: np.ndarray, near_robot: np.ndarray) -> list[dict[str, Any]]:
        known = seen & np.isfinite(self.top) & ~near_robot
        diff = np.where(known, new - np.nan_to_num(self.top), 0.0)
        cand = known & (np.abs(diff) > CHANGE_M)
        if not cand.any():
            return []
        comp, n = ndimage.label(cand, structure=np.ones((3, 3)))
        out = []
        min_cells = CHANGE_MIN_AREA_M2 / self.res ** 2
        for c in range(1, n + 1):
            m = comp == c
            if m.sum() < min_cells:
                continue
            ii, jj = np.nonzero(m)
            ids = sorted(set(int(v) for v in self.label[m] if v > 0))
            out.append({"where": [round(float(self.xc[ii].mean()), 3), round(float(self.yc[jj].mean()), 3)],
                        "area_cm2": round(float(m.sum() * self.res ** 2 * 1e4), 1),
                        "change_cm": round(float(np.median(diff[m])) * 100, 1),
                        "since_decision": int(self.seen_at[m].min()), "ids": ids})
        return out

    # ── labels ───────────────────────────────────────────────────────────

    def set_label(self, points: np.ndarray, oid: int, table_fn) -> int:
        """Give the cells under an object's measured points its id; returns how many cells."""
        if points is None or not len(points):
            return 0
        h = points[:, 2] - table_fn(points[:, 0], points[:, 1])
        p = points[h > TABLE_EPS_M]
        i, j, ok = self.cells_of(p[:, :2])
        m = np.zeros((self.nx, self.ny), bool)
        m[i[ok], j[ok]] = True
        m &= np.isfinite(self.top) & (np.nan_to_num(self.top) > TABLE_EPS_M)
        self.label[(self.label == oid) & ~m] = 0
        self.label[m] = oid
        self.label_top[m] = self.top[m]
        return int(m.sum())

    def cells_with(self, oid: int) -> np.ndarray:
        return self.label == oid

    def visible_share(self, oid: int) -> float:
        m = self.label == oid
        return float(self.visible[m].mean()) if m.any() else 0.0

    # ── things near a motion ─────────────────────────────────────────────

    def robot_tree(self) -> cKDTree | None:
        if self._robot_tree is None and self._robot_obs is not None and len(self._robot_obs):
            self._robot_tree = cKDTree(self._robot_obs)
        return self._robot_tree

    def things(self, crop: tuple[slice, slice], names: dict[int, str], exclude_ids=()) -> list[Thing]:
        """The things in a crop of the map, each with a KD-tree of its surface (tops and sides of its columns)."""
        si, sj = crop
        top = self.top[si, sj]
        lab = self.label[si, sj]
        known = np.isfinite(top) & (np.nan_to_num(top) > TABLE_EPS_M)
        ex = np.isin(lab, list(exclude_ids)) if len(exclude_ids) else np.zeros(lab.shape, bool)
        out: list[Thing] = []
        for oid in sorted(set(int(v) for v in np.unique(lab[known & ~ex])) - {0}):
            m = known & (lab == oid)
            out.append(Thing(f"id:{oid}", names.get(oid) or f"#{oid}", np.where(m, top, 0.0), kind="object"))
        rest = known & (lab == 0) & ~ex
        if rest.any():
            comp, n = ndimage.label(rest, structure=np.ones((3, 3)))
            for c in range(1, n + 1):
                m = comp == c
                ii, jj = np.nonzero(m)
                xy = (round(float(self.xc[si][ii].mean()), 2), round(float(self.yc[sj][jj].mean()), 2))
                out.append(Thing(f"unnamed:{c}", f"something not measured, around [{xy[0]}, {xy[1]}]",
                                 np.where(m, top, 0.0), kind="unnamed", where=xy))
        never = ~np.isfinite(top)
        view = self.in_view[si, sj] if self.in_view is not None else np.ones(top.shape, bool)
        hidden = never & view & (self.hide[si, sj] > TABLE_EPS_M)
        if hidden.any():
            out.append(Thing("unseen", "space the head camera does not see", np.where(hidden, self.hide[si, sj], 0.0),
                             kind="unseen"))
        x = self.xc[si]
        y = self.yc[sj]
        for t in out:
            t.tree = cKDTree(_column_surface(t.tops, x, y, self.res))
        return out

    def crop_for(self, pts: np.ndarray, table_fn, margin: float = REPORT_M) -> tuple[slice, slice] | None:
        h = pts[:, 2] - table_fn(pts[:, 0], pts[:, 1])
        p = pts[h < self.HMAX_M + margin]
        if not len(p):
            return None
        lo, hi = p[:, :2].min(0) - margin - self.res, p[:, :2].max(0) + margin + self.res
        i0, j0 = int(np.floor((lo[0] - self.x0) / self.res)), int(np.floor((lo[1] - self.y0) / self.res))
        i1, j1 = int(np.ceil((hi[0] - self.x0) / self.res)), int(np.ceil((hi[1] - self.y0) / self.res))
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, self.nx), min(j1, self.ny)
        if i1 <= i0 or j1 <= j0:
            return None
        return slice(i0, i1), slice(j0, j1)

    def describe_cell(self, x: float, y: float) -> str:
        i, j, ok = self.cells_of(np.array([[x, y]]))
        if not ok[0]:
            return "outside the mapped work area"
        i, j = i[0], j[0]
        if self.in_view is not None and not self.in_view[i, j] and not np.isfinite(self.top[i, j]):
            return "outside the head camera's view (it never sees there)"
        if np.isfinite(self.top[i, j]):
            what = "the table" if self.top[i, j] <= TABLE_EPS_M else f"a surface {self.top[i, j] * 100:.1f} cm over the table"
            when = "now" if self.visible[i, j] else f"at decision {self.seen_at[i, j]} (not seen now)"
            return f"the head camera saw {what} there {when}"
        return f"the head camera does not see there; something up to {self.hide[i, j] * 100:.0f} cm high may stand there, or nothing"


def _column_surface(tops: np.ndarray, x: np.ndarray, y: np.ndarray, res: float) -> np.ndarray:
    """Points on the surface of the solid made of columns (cell footprint x [0, top]): the top of every column
    and the side faces where a neighbouring column is lower."""
    ii, jj = np.nonzero(tops > 0)
    pts = [np.c_[x[ii], y[jj], tops[ii, jj]]]
    pad = np.pad(tops, 1, mode="edge")         # the crop's edge is not a side face
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = pad[1 + di:1 + di + tops.shape[0], 1 + dj:1 + dj + tops.shape[1]]
        lower = (tops > 0) & (nb < tops)
        a, b = np.nonzero(lower)
        if not len(a):
            continue
        lo, hi = nb[a, b], tops[a, b]
        n = np.maximum(1, np.ceil((hi - lo) / res).astype(int))
        rep = np.repeat(np.arange(len(a)), n)
        k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        z = lo[rep] + (k + 0.5) * (hi[rep] - lo[rep]) / n[rep]
        pts.append(np.c_[x[a[rep]] + di * res / 2, y[b[rep]] + dj * res / 2, z])
    return np.vstack(pts) if pts else np.zeros((0, 3))


@dataclass
class Approach:
    thing: Thing
    mover: str
    dist: float           # signed, m (negative: into the thing)
    frac: float           # where along the motion (0..1)
    point: np.ndarray
    per_row: list = field(default_factory=list)   # min signed distance per row (nan where not near)
    surf: np.ndarray | None = None                # the nearest point of the thing's surface (x, y, height)
    started_in: bool = False                      # already into it at the start and never deeper along the way


def clearance(hm: HeightMap, table_fn, rows: list[dict[str, np.ndarray]], names: dict[int, str],
              exclude_ids=(), report_m: float = REPORT_M) -> list[Approach]:
    """Closest approaches of moving point sets to the things in the map. `rows`: per waypoint (first = now),
    {mover words: (N, 3) base-frame points}. Seen things: within `report_m` or entered. The unseen space: only
    entered, and not within 3 cm of where the robot was when the map was made (the robot's own shadow)."""
    allp = np.vstack([p for r in rows for p in r.values() if len(p)]) if rows else np.zeros((0, 3))
    if not len(allp):
        return []
    crop = hm.crop_for(allp, table_fn, report_m)
    if crop is None:
        return []
    things = hm.things(crop, names, exclude_ids)
    if not things:
        return []
    si, sj = crop
    x0c, y0c = hm.xc[si][0] - hm.res / 2, hm.yc[sj][0] - hm.res / 2
    rtree = hm.robot_tree()
    best: dict[tuple[str, str], Approach] = {}
    n = len(rows)
    for k, row in enumerate(rows):
        for mover, pts in row.items():
            if not len(pts):
                continue
            h = pts[:, 2] - table_fn(pts[:, 0], pts[:, 1])
            ci = np.floor((pts[:, 0] - x0c) / hm.res).astype(int)
            cj = np.floor((pts[:, 1] - y0c) / hm.res).astype(int)
            inb = (ci >= 0) & (ci < si.stop - si.start) & (cj >= 0) & (cj < sj.stop - sj.start)
            q = np.c_[pts[:, :2], h]
            for t in things:
                d, ix = t.tree.query(q, k=1, distance_upper_bound=report_m + 0.01)
                inside = np.zeros(len(pts), bool)
                col = np.zeros(len(pts))
                col[inb] = t.tops[ci[inb], cj[inb]]
                inside[inb] = (col[inb] > 0) & (h[inb] < col[inb]) & (h[inb] >= -0.005)
                if inside.any():                       # how deep: the nearest surface, however far (no cap)
                    d[inside], ix[inside] = t.tree.query(q[inside], k=1)
                sd = np.where(inside, -d, d)
                if t.kind == "unseen":
                    sd = np.where(inside, sd, np.inf)        # the unseen space: only what goes into it
                    if rtree is not None and inside.any():
                        dr, _ = rtree.query(pts[inside], k=1, distance_upper_bound=0.03)
                        tmp = sd[inside]
                        tmp[np.isfinite(dr)] = np.inf          # next to where the robot was: its own shadow
                        sd[inside] = tmp
                if not np.isfinite(sd).any():
                    continue
                a = int(np.argmin(sd))
                m = float(sd[a])
                key = (t.key, mover)
                ap = best.get(key)
                if ap is None:
                    ap = best[key] = Approach(t, mover, np.inf, 0.0, pts[a], [np.nan] * n)
                ap.per_row[k] = m
                if m < ap.dist:
                    ap.dist, ap.frac, ap.point = m, (k / (n - 1) if n > 1 else 1.0), pts[a]
                    ap.surf = t.tree.data[ix[a]] if ix[a] < t.tree.n else None
    # Omit initial proximity when the part only moves away.
    out = [ap for ap in best.values() if ap.dist < 0 or (ap.dist < report_m and ap.frac > 0)]
    # Summarize existing overlaps that deepen by at most one map cell, leaving space for new contacts.
    for ap in out:
        p0 = ap.per_row[0] if ap.per_row else np.nan
        ap.started_in = bool(np.isfinite(p0) and p0 < 0 and ap.dist >= p0 - hm.res)
    return out


def _is_hand_mover(mover: str) -> bool:
    return mover.startswith("`") or any(w in mover for w in ("finger", "thumb", "index", "middle", "ring", "pinky",
                                                            "palm", "little"))


def blind_parts(hm: HeightMap, table_fn, rows: list[dict[str, np.ndarray]], low_m: float = 0.25) -> list[str]:
    """Movers that pass, below `low_m` over the table, where the map knows nothing: the strip the head camera never
    sees, or outside the mapped work area (silence there read as "clear")."""
    out = {}
    for k, row in enumerate(rows):
        for mover, pts in row.items():
            if mover in out or not len(pts) or not _is_hand_mover(mover):   # the hand and what it carries
                continue
            h = pts[:, 2] - table_fn(pts[:, 0], pts[:, 1])
            low = pts[(h < low_m) & (h > -0.02)]
            if not len(low):
                continue
            i, j, ok = hm.cells_of(low[:, :2])
            never = np.zeros(len(low), bool)
            if hm.in_view is not None:
                never[ok] = ~hm.in_view[i[ok], j[ok]] & ~np.isfinite(hm.top[i[ok], j[ok]])
            if (~ok).any():
                out[mover] = "outside the mapped work area"
            elif never.any():
                out[mover] = "where the head camera never sees (next to the robot)"
    return [f"{m} passes {w}: nothing is known there" for m, w in out.items()]


def _is_arm_part(mover: str) -> bool:
    return any(w in mover for w in ("wrist", "arm link", "adapter", "camera"))


def report_lines(aps: list[Approach], hm: HeightMap, profiles: int = 3) -> dict[str, Any]:
    """The model-facing clearance report: per thing, the closest robot part, any wrist/arm part within reach, and
    each assumed object; the unseen space only where something would go into it; the closest few with how the
    distance changes along the way."""
    by_thing: dict[str, list[Approach]] = {}
    started: dict[str, list[Approach]] = {}
    for ap in aps:
        if ap.started_in:
            started.setdefault(ap.mover, []).append(ap)
            continue
        by_thing.setdefault(ap.thing.key, []).append(ap)
    lines, picked = [], []
    for key, lst in by_thing.items():
        lst.sort(key=lambda a: a.dist)
        assumed = [a for a in lst if a.mover.startswith("`")]
        robot = [a for a in lst if not a.mover.startswith("`")]
        pick = assumed[:2] + robot[:1] + [a for a in robot[1:] if _is_arm_part(a.mover)][:1]
        if key == "unseen":
            pick = [a for a in lst if a.dist < 0][:2]
        for a in pick:
            picked.append(a)
            lines.append(_line(a, hm))
    picked.sort(key=lambda a: a.dist)
    prof = []
    for a in picked[:profiles]:
        if len(a.per_row) < 2:
            continue
        idx = [round(f * (len(a.per_row) - 1)) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
        vals = [a.per_row[i] for i in idx]
        txt = " -> ".join(f"{int(f * 100)}% " + ("far" if not np.isfinite(v) else f"{v * 100:.1f}")
                          for f, v in zip((0.0, 0.25, 0.5, 0.75, 1.0), vals))
        prof.append(f"{a.mover} to {_thing_words(a)}: {txt} cm (negative = into it)")
    already = []
    for mover, lst in started.items():
        lst.sort(key=lambda a: a.per_row[0])
        d = sorted(-a.per_row[0] * 100 for a in lst)
        span = f"{d[0]:.1f} cm" if d[-1] - d[0] < 0.05 else f"{d[0]:.1f}-{d[-1]:.1f} cm"
        what = "; ".join(_thing_words(a) for a in lst[:3]) + ("; ..." if len(lst) > 3 else "")
        already.append(f"{mover} is already {span} into {len(lst)} thing{'s' if len(lst) > 1 else ''} where it is now "
                       f"({what}) and goes no deeper into {'them' if len(lst) > 1 else 'it'} along the way; not listed "
                       f"in closest")
    head = finger_headline(aps)
    # HEADER's facts are in the system prompt once (`clearance`), not in
    # every motion's report
    return {**({"fingers_at_objects": head} if head else {}),
            "closest": lines or ["nothing within 3 cm, and nothing entered" + (" beyond already_in_at_start"
                                                                              if already else "")],
            **({"along_the_way": prof} if prof else {}), **({"already_in_at_start": already} if already else {})}


_FINGER_WORDS = ("thumb", "index", "middle", "ring", "little", "pinky", "finger")


def _is_finger_part(mover: str) -> bool:
    m = mover.lower()
    return not mover.startswith("`") and not _is_arm_part(mover) and any(w in m for w in _FINGER_WORDS)


def finger_headline(aps: list[Approach], within_m: float = 0.01) -> str | None:
    """Lead the clearance report with the deepest approach per finger and object within `within_m` of a
    visible surface."""
    best: dict[tuple[str, str], Approach] = {}
    for a in aps:
        if a.started_in or a.thing.kind == "unseen" or not _is_finger_part(a.mover) or a.dist >= within_m:
            continue
        k = (a.mover, a.thing.key)
        if k not in best or a.dist < best[k].dist:
            best[k] = a
    if not best:
        return None
    rows = sorted(best.values(), key=lambda a: a.dist)
    words = [(f"{a.mover} would go {-a.dist * 100:.1f} cm into" if a.dist < 0 else f"{a.mover} comes within "
              f"{a.dist * 100:.1f} cm of") + f" {_thing_words(a)} at {int(round(a.frac * 100))}% of the way" for a in rows[:4]]
    more = f" (and {len(rows) - 4} more)" if len(rows) > 4 else ""
    return "FINGERS AT OBJECTS: " + "; ".join(words) + more


def _thing_words(a: Approach) -> str:
    t = a.thing
    if t.kind == "unseen":
        return "the space the head camera does not see"
    return f"`{t.words}`" if t.kind == "object" else t.words


def _line(a: Approach, hm: HeightMap) -> str:
    t = a.thing
    arm = " (a wrist/arm part)" if _is_arm_part(a.mover) else ""
    at = f"at {int(round(a.frac * 100))}% of the way"
    if t.kind == "unseen":
        i, j, ok = hm.cells_of(a.point[None, :2])
        hide = float(hm.hide[i[0], j[0]]) if ok[0] else hm.HMAX_M
        return (f"{a.mover}{arm} would go {-a.dist * 100:.1f} cm into space the head camera does not see (at "
                f"[{a.point[0]:.2f}, {a.point[1]:.2f}]; from the table up to {hide * 100:.0f} cm something may be "
                f"there, or nothing), deepest {at}")
    name = f"`{t.words}`" if t.kind == "object" else t.words
    sees = "sees"
    if a.surf is not None:
        i, j, ok = hm.cells_of(np.asarray(a.surf)[None, :2])
        if ok[0] and not hm.visible[i[0], j[0]] and hm.seen_at[i[0], j[0]] >= 0:
            sees = f"saw at decision {hm.seen_at[i[0], j[0]]} (not seen now)"
    if a.dist < 0:
        return (f"{a.mover}{arm} would go {-a.dist * 100:.1f} cm below the surface the head camera {sees} of {name} "
                f"(it cannot see how far down that goes), deepest {at}")
    return f"{a.mover}{arm} comes within {a.dist * 100:.1f} cm of the surface the head camera {sees} of {name}, {at}"
