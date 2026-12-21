"""Scene perception tools of the Executor: the height map kept
up to date at every observation, `scan_scene`, `measure_object`, the object registry, the clearance report of a
planned motion, and the model's per-call `assume`. Facts only: nothing here refuses a motion.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from we_harness import geometry as g
from we_harness import scene as S
from we_harness.backends.base import SIDES

MAX_STORED_POINTS = 1500       # per measured object (for `assume`)
SCAN_GRID_PX = 22              # one segmentation prompt per this many pixels of seen surface
SCAN_MAX_PROMPTS = 320            # Bound the number of segmentation points in a scan.
SCAN_MAX_FLAT = 30             # prompts on low, flat patches (lids) at most
SCAN_FLAT_MIN_CELLS = 40       # a flat patch of the 2.5 mm map this big (2.5 cm^2) gets a prompt
NEAR_HAND_M = 0.10             # measure_object gives the pose relative to a hand within this distance
HAND_KEYS = {"left_hand": "left", "right_hand": "right"}


def _r(x, n: int = 3) -> list[float]:
    return [round(float(v), n) for v in x]


class SceneTools:
    """Mixed into Executor. Needs: self.backend, self.state (objects, names, next_id, motions, pending_recall),
    self.decision, self.hm, posture_now, reference_hand, posture_axes_hand."""

    # ── the map ──────────────────────────────────────────────────────────

    def _table_fn(self):
        b = self.backend
        return lambda x, y: b.table_at(x, y)

    def _robot_points(self, stride: int = 3) -> np.ndarray | None:
        f = getattr(self.backend, "robot_points", None)
        return f(stride) if f else None

    def refresh_scene(self, decision: int | None = None) -> bool:
        """Update the height map from the head camera's depth now (the loop calls it before every observation).
        False when this backend has no depth."""
        if self.hm is None:
            return False
        dep = getattr(self.backend, "ego_depth", lambda: None)()
        if dep is None:
            self.scene_note = (f"the head camera's depth could not be read at decision {self.decision}; the map is from "
                               f"decision {self.hm.decision}" if self.hm.decision >= 0 else
                               "the head camera's depth could not be read yet: there is no map")
            return False
        self.scene_note = ""
        self.hm.update(dep, self._table_fn(), self.decision if decision is None else decision, self._robot_points())
        self._dep = dep
        self._map_motions = self.state.motions
        if getattr(self, "_relabel", False):
            # a map built in a new process after a restart: the measured objects' ids go back on their cells
            for oid, o in self.state.objects.items():
                if len(o.get("points", [])):
                    self.hm.set_label(np.asarray(o["points"], float), oid, self._table_fn())
            self._relabel = False
        return True

    def object_words(self, oid: int) -> str:
        o = self.state.objects.get(oid) or {}
        return o.get("name") or f"#{oid}"

    def names_map(self) -> dict[int, str]:
        return {oid: self.object_words(oid) for oid in self.state.objects}

    def resolve_object(self, ref) -> int | None:
        """An object by name, `#3`, `3` or 3."""
        if ref is None:
            return None
        if isinstance(ref, (int, float)) and int(ref) in self.state.objects:
            return int(ref)
        s = str(ref).strip().strip("`")
        if s in self.state.names:
            return self.state.names[s]
        if s.lstrip("#").isdigit() and int(s.lstrip("#")) in self.state.objects:
            return int(s.lstrip("#"))
        return None

    # ── measuring from a mask ────────────────────────────────────────────

    def _geometry(self, snap, dep, mask) -> tuple[dict | None, dict, np.ndarray | None]:
        """(model-facing geometry incl. both frames, quality, the object's points) from a colour-image mask."""
        from we_harness import shape

        cam = snap.cameras["ego_camera"]
        tf = lambda x, y: g.table_at(snap, x, y)      # noqa: E731
        flat = self._flat_geometry(snap, dep, mask, cam, tf)
        if flat is not None:
            return flat
        sel = dep.points_in_mask(cam.K, cam.distortion, mask, tf)
        f = shape.from_object_points(sel["points"], sel["zc"], tf)
        if not f.get("ok"):
            return None, {"why": f.get("why")}, None
        # Use the fraction of the mask with depth above the table cut.
        q = {"coverage": sel.get("coverage_above", sel["coverage"]), "inlier_fraction": f["inlier_fraction"],
             "component_fraction": f["component_fraction"]}
        Pk = f["_points"]
        hk = Pk[:, 2] - np.array([g.table_at(snap, x, y) for x, y in Pk[:, :2]])
        up = shape.upright_frame(Pk, hk)
        ot = shape.open_top(Pk, hk)
        geo = {"upright_frame": {"footprint_centre": _r(up["footprint_centre"]), "long_axis": _r(up["long_axis"], 2),
                                 "long_extent_m": round(up["long_extent_m"], 3), "short_axis": _r(up["short_axis"], 2),
                                 "short_extent_m": round(up["short_extent_m"], 3), "height_over_table_m": round(up["height_m"], 3),
                                 "yaw_deg": round(up["yaw_deg"], 1),
                                 "note": "one axis vertical, the footprint seen from above (fits a thing standing on the table)"},
               "free_3d": shape.describe(f),
               "top_over_table_m": round(f["top_over_table_m"], 3), "bottom_over_table_m": round(f["bottom_over_table_m"], 3),
               **({"open_top": {"rim_centre": _r(ot["rim_centre"]), "rim_radius_m": round(ot["rim_radius_m"], 3),
                                "inside_floor_over_table_m": round(ot["inside_floor_over_table_m"], 3)}} if ot else {}),
               "depth_points": f["points"], "quality": q,
               "note": "from the surfaces the head camera sees: a side it does not see is not in the extents"}
        return geo, q, Pk

    def _flat_geometry(self, snap, dep, mask, cam, tf) -> tuple[dict, dict, np.ndarray] | None:
        """B: an object whose top is under FLAT_TOP_M over the table (a lid, a coaster, a sheet) is
        measured from its mask's outline, not its depth points (an 8 mm lid's points lie within the table's depth
        noise; most were cut as table and its extents came out a third to a half too small). None: not flat, or no
        outline. q also says whether the depth shows it raised over the table around it (`raised`, for scan_scene)."""
        from we_harness import shape

        if int(np.asarray(mask, bool).sum()) < FLAT_MIN_PX:
            # Edge pixels dominate very small outlines. Keep these objects on the depth path.
            return None
        allp = dep.points_in_mask(cam.K, cam.distortion, mask)
        P = allp["points"]
        if len(P) < 30:
            return None
        h = P[:, 2] - np.array([tf(x, y) for x, y in P[:, :2]])
        top = float(np.percentile(h, 98))
        if top >= FLAT_TOP_M:
            return None
        top = max(top, 0.0)
        z0 = float(tf(*np.median(P[:, :2], axis=0)))
        fo = _flat_outline(cam, mask, z0, top)
        if fo is None:
            return None
        L, Sx = fo["long_extent_m"], fo["short_extent_m"]
        la, sa = np.r_[fo["long_axis"], 0.0], np.r_[fo["short_axis"], 0.0]
        c3 = np.r_[fo["centre"], z0 + top / 2]
        order = sorted([(L, la), (Sx, sa), (top, np.array([0.0, 0.0, 1.0]))], key=lambda t: -t[0])
        a0, a2 = order[0][1].copy(), order[2][1].copy()
        if a0[0] < -1e-9 or (abs(a0[0]) <= 1e-9 and a0[1] < 0):
            a0 = -a0
        if a2[2] < -1e-9 or (abs(a2[2]) <= 1e-9 and a2[0] < 0):
            a2 = -a2
        f = {"centre": c3, "axes": np.vstack([a0, np.cross(a2, a0), a2]), "extents": np.array([t[0] for t in order])}
        Pk = np.c_[fo["cells"], np.full(len(fo["cells"]), z0 + top)]
        q = {"coverage": allp["coverage"], "inlier_fraction": 1.0, "component_fraction": fo["component_fraction"]}
        geo = {"upright_frame": {"footprint_centre": _r(fo["centre"]), "long_axis": _r(la, 2), "long_extent_m": round(L, 3),
                                 "short_axis": _r(sa, 2), "short_extent_m": round(Sx, 3),
                                 "height_over_table_m": round(top, 3), "yaw_deg": round(fo["yaw_deg"], 1),
                                 "note": "one axis vertical, the footprint seen from above (fits a thing lying flat on the table)"},
               "free_3d": shape.describe(f), "top_over_table_m": round(top, 3), "bottom_over_table_m": 0.0,
               "depth_points": int(len(P)), "quality": dict(q),
               "footprint_from": ("the outline of its mask in the image, met with the table and with its top height (a "
                                  "flat object: its depth points lie within the table's depth noise); the height from "
                                  "the depth")}
        q.update(flat=True, raised=_raised_over_ring(dep, cam, mask, tf, h))
        return geo, q, Pk

    def _relative_to_hands(self, snap, pts: np.ndarray, centre: np.ndarray, axes) -> dict[str, Any]:
        """For a hand within NEAR_HAND_M of the object: its centre from the hand's reference point along the hand's
        axes, and the angles between the object's axes and the hand's (facts; whether it is held is not judged)."""
        out = {}
        no_post = getattr(self, "ablation", None) == "no_postures"     # no posture point or axis
        for side in SIDES:
            ref_h, label = self.reference_hand(side, "tip_midpoint" if no_post else "posture", snap)
            ref = g.to_base(snap, side, ref_h)
            if float(np.min(np.linalg.norm(pts - ref, axis=1))) > NEAR_HAND_M:
                continue
            ax = g.hand_axes(snap, side)
            d = centre - ref
            rel = {"reference": label, "centre_from_reference_cm": {k: round(float(np.dot(d, np.asarray(v))) * 100, 1)
                                                                    for k, v in ax.items()}}
            post, _ = self.posture_now(side, snap)
            pax = None if no_post else self.posture_axes_hand(side, post)
            if pax:
                _, rot = g.hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
                k, v = next(iter(pax.items()))
                pa = rot @ np.asarray(v, float)
                pa /= np.linalg.norm(pa)
                names = ("longest", "middle", "thinnest")
                rel[f"angle_to_{k}_deg"] = {n: round(float(np.degrees(np.arccos(min(1.0, abs(float(np.dot(pa, a))))))), 0)
                                            for n, a in zip(names, axes)}
            out[f"relative_to_{side}_hand"] = rel
        return out

    def _shared_with(self, pts: np.ndarray, oid: int) -> str | None:
        """Check whether another object already owns most cells before assigning them to `oid`."""
        if self.hm is None or pts is None or not len(pts):
            return None
        h = pts[:, 2] - self._table_fn()(pts[:, 0], pts[:, 1])
        i, j, ok = self.hm.cells_of(pts[h > 0.004][:, :2])
        cells = np.unique(np.c_[i[ok], j[ok]], axis=0)
        if not len(cells):
            return None
        labs = self.hm.label[cells[:, 0], cells[:, 1]]
        labs = labs[(labs > 0) & (labs != oid)]
        if not len(labs):
            return None
        vals, cnt = np.unique(labs, return_counts=True)
        k, share = int(vals[np.argmax(cnt)]), float(cnt.max()) / len(cells)
        if share < 0.5 or k not in self.state.objects:
            return None
        o = self.state.objects[k]
        return (f"{share:.0%} of this object's place on the map is where #{k}"
                + (f" `{o['name']}`" if o.get("name") else "") + f" (measured at decision {o.get('measured_at')}) was: "
                f"the same thing measured under two names, or one thing in or on the other; those places now carry "
                f"#{oid}")

    def _register(self, oid: int | None, name: str, geo: dict, pts: np.ndarray, reliable: bool, pixel_hint=None) -> int:
        st = self.state
        if oid is None:
            oid = st.next_id
            st.next_id += 1
        prev = st.objects.get(oid) or {}
        sub = pts[np.linspace(0, len(pts) - 1, min(len(pts), MAX_STORED_POINTS)).astype(int)] if len(pts) else pts
        o = {"id": oid, "name": prev.get("name"), "centre": geo["free_3d"]["centre"],
             "extents_m": [geo["free_3d"][f"{n}_extent_m"] for n in ("longest", "middle", "thinnest")],
             "upright": geo["upright_frame"], "top_over_table_m": geo["top_over_table_m"],
             "points": sub, "measured_at": self.decision, "motions_at": st.motions, "reliable": bool(reliable)}
        if name:
            for k, v in list(st.names.items()):
                if v == oid and k != name:
                    del st.names[k]
            if name in st.names and st.names[name] != oid:          # the name moves to this object
                other = st.objects.get(st.names[name])
                if other is not None:
                    other["name"] = None
            st.names[name] = oid
            o["name"] = name
        st.objects[oid] = o
        if self.hm is not None:
            self.hm.set_label(pts, oid, self._table_fn())
        return oid

    def _match_id(self, pts: np.ndarray, centre, geo: dict | None = None, name: str = "") -> int | None:
        """The registered object these points are: the id most of their map cells carry, else the nearest centre
        within 4 cm, provided the sizes agree and the names do not differ."""
        def same(oid) -> bool:
            o = self.state.objects.get(oid)
            if o is None:
                return False
            if name and o.get("name") and o["name"] != name:
                return False                      # the model calls it something else
            if geo is None:
                return True
            up_new, up_old = geo["upright_frame"], o.get("upright") or {}
            a_new = up_new["long_extent_m"] * up_new["short_extent_m"]
            a_old = up_old.get("long_extent_m", 0) * up_old.get("short_extent_m", 0)
            h_new, h_old = up_new["height_over_table_m"], up_old.get("height_over_table_m", 0)
            area_ok = a_old > 0 and 0.5 < a_new / a_old < 2.0
            height_ok = h_old > 0 and 0.67 < h_new / h_old < 1.5
            return area_ok and height_ok

        if self.hm is not None and len(pts):
            i, j, ok = self.hm.cells_of(pts[:, :2])
            labs = self.hm.label[i[ok], j[ok]]
            labs = labs[labs > 0]
            if len(labs):
                vals, cnt = np.unique(labs, return_counts=True)
                top = int(vals[np.argmax(cnt)])
                if cnt.max() > 0.5 * ok.sum() and same(top):
                    return top
        best = None
        for oid, o in self.state.objects.items():
            d = float(np.linalg.norm(np.asarray(o["centre"]) - np.asarray(centre)))
            if d < 0.04 and (best is None or d < best[0]) and same(oid):
                best = (d, oid)
        return None if best is None else best[1]

    # ── measure_object ───────────────────────────────────────────────────

    #: Measurements below these thresholds are marked unreliable.
    MEASURE_MIN = {"coverage": 0.5, "inlier_fraction": 0.7, "component_fraction": 0.6}

    def measure_object(self, a: dict[str, Any]) -> dict[str, Any]:
        from we_harness import shape

        name = (a.get("name") or "").strip()
        pixels = [p for p in (a.get("pixels") or []) if p is not None]
        names = [n for n in (a.get("points") or []) if n]
        want_id = int(a.get("object_id") or 0) or None
        if want_id is not None and want_id not in self.state.objects:
            return {"ok": False, "error": f"no object #{want_id}; known: {self._known()}"}
        camera = a.get("camera") or "ego_camera"
        if camera not in ("ego_camera", "wrist_left", "wrist_right"):
            return {"ok": False, "error": f"camera must be ego_camera, wrist_left or wrist_right, not {camera!r}"}
        snap = self.backend.snapshot(with_images=True)
        if not pixels and want_id is not None:
            pixels = self._prompt_pixels(snap, self.state.objects[want_id]["points"], camera)
            if not pixels:
                return {"ok": False, "error": f"#{want_id} is not in {camera}'s view now (where it was last measured); "
                                              f"give pixels on it"}
        if not pixels and len(names) < 2:
            return {"ok": False, "error": f"give pixels on the object in {camera}, an object_id, or at least two located points"}
        rep: dict[str, Any] = {"ok": True, **({"name": name} if name else {})}
        if names:
            missing = [n for n in names if n not in self.state.points]
            if missing:
                return {"ok": False, "error": f"not located: {missing}; located: {sorted(self.state.points)}"}
            f = shape.from_located_points(np.array([self.state.points[n] for n in names]))
            if not f["ok"]:
                rep["from_points"] = {"error": f["why"]}
            elif "axis" in f:
                rep["from_points"] = {"points": names, "centre": _r(f["centre"]), "direction": _r(f["axis"], 2),
                                      "length_m": round(f["length_m"], 3)}
            else:
                rep["from_points"] = {"points": names, **shape.describe(f),
                                      "note": "thinnest axis = the normal of the plane through the points"}
        if pixels and camera != "ego_camera":
            seg = self._measure_wrist(snap, camera, name, pixels, int(a.get("candidate") or 0), want_id)
            rep.update(seg)
            if not seg.get("ok", True):
                rep["ok"] = bool(names) and "error" not in rep.get("from_points", {"error": 1})
            return rep
        if pixels:
            seg = self._measure_segmented(snap, name, pixels, int(a.get("candidate") or 0), want_id)
            rep.update(seg)
            if not seg.get("ok", True):
                rep["ok"] = bool(names) and "error" not in rep.get("from_points", {"error": 1})
        return rep

    def _known(self) -> str:
        return ", ".join(f"#{k}" + (f" `{o['name']}`" if o.get("name") else "") for k, o in self.state.objects.items()) or "none"

    def _prompt_pixels(self, snap, pts: np.ndarray, camera: str = "ego_camera") -> list:
        """Three prompts on a registered object's last points as `camera` would see them now."""
        cam = snap.cameras.get(camera)
        if cam is None or pts is None or not len(pts):
            return []
        uv = _project(cam, np.asarray(pts, float))
        ok = np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        uv = uv[ok]
        if len(uv) < 3:
            return []
        c = np.median(uv, axis=0)
        near = uv[np.argsort(np.linalg.norm(uv - c, axis=1))[: max(3, len(uv) // 4)]]
        idx = np.linspace(0, len(near) - 1, 3).astype(int)
        return [[float(near[i, 0]), float(near[i, 1])] for i in idx]

    def _segmenter(self):
        from we_harness.perception import client

        return getattr(self.backend, "segment", None) or client.segment, \
            getattr(self.backend, "segment_many", None) or client.segment_many

    def _measure_segmented(self, snap, name: str, pixels, candidate: int, want_id: int | None) -> dict[str, Any]:
        from we_harness.actions import _overlay
        from we_harness.types import Image

        cam = snap.cameras.get("ego_camera")
        img = next((i for i in snap.images if i.camera == "ego_camera"), None)
        dep = getattr(self.backend, "ego_depth", lambda: None)()
        if cam is None or img is None:
            return {"ok": False, "error": "no ego_camera image now"}
        seg1, _ = self._segmenter()
        try:
            seg = seg1(img.jpeg, pixels)
        except Exception as e:  # noqa: BLE001 - the service is down or failed
            return {"ok": False, "error": f"segmentation unavailable ({type(e).__name__}: {e}); use located points"}
        masks, scores = seg["masks"], seg["scores"]
        inside = [all(m[int(round(v)), int(round(u))] for u, v in pixels
                      if 0 <= int(round(v)) < m.shape[0] and 0 <= int(round(u)) < m.shape[1]) for m in masks]
        cands = [{"candidate": i + 1, "score": scores[i], "area_px": int(masks[i].sum()), "contains_your_pixels": inside[i]}
                 for i in range(len(masks))]
        if candidate:
            k = candidate - 1
            if not 0 <= k < len(masks):
                return {"ok": False, "error": f"candidate must be 1..{len(masks)}"}
            seg_warn = None
        else:
            k, seg_warn = _choose_mask(masks, scores, pixels)
        out: dict[str, Any] = {"segmentation": {"candidates": cands, "chosen": k + 1, "seconds": seg.get("seconds"),
                                                "overlay": "attached to the next observation",
                                                **({"warning": seg_warn} if seg_warn else {})}}
        geo = None
        if dep is not None:
            geo, q, pts = self._geometry(snap, dep, masks[k])
            if geo is not None:
                reliable = all(q[kk] >= v for kk, v in self.MEASURE_MIN.items())
                oid = want_id or (self.state.names.get(name) if name else None) or \
                    self._match_id(pts, geo["free_3d"]["centre"], geo, name)
                shared = self._shared_with(pts, oid if oid is not None else self.state.next_id)
                oid = self._register(oid, name, geo, pts, reliable)
                if shared:
                    out["shares_the_place_of"] = shared
                c = np.asarray(geo["free_3d"]["centre"], float)
                axes = [np.asarray(geo["free_3d"][f"{n}_axis"], float) for n in ("longest", "middle", "thinnest")]
                rel = self._relative_to_hands(snap, pts, c, axes)
                out.update({"object": f"#{oid}" + (f" `{self.state.objects[oid]['name']}`" if self.state.objects[oid].get("name") else ""),
                            "measured": geo, "reliable": reliable, **rel})
                small = None if q.get("flat") else _small_object_note(geo)
                if small:
                    out["small_object"] = small
                # no "corrected" values beside the raw ones and no bias numbers in the words; the
                # head camera's bias is re-measured on the rig and corrected in the measurement itself
                # (_head_camera_corrected stays for that, not reported)
                thin = None if q.get("flat") else _thin_or_slanted_note(geo, q)
                if thin:
                    out["thin_or_slanted"] = thin
                dq, dwhy = _direction_quality(masks[k], len(pts), geo, _robot_mask(cam, self._robot_points(stride=4),
                                                                                    *np.asarray(masks[k]).shape))
                out["direction_reliable"] = dq
                if not dq:
                    out["direction_note"] = dwhy
                if name:
                    self.state.points[name] = c
                geo_draw = {"_centre": c, "_axes": axes,
                            "_extents": [geo["free_3d"][f"{n}_extent_m"] for n in ("longest", "middle", "thinnest")]}
            else:
                out.update({"measured": None, "reliable": False, "measure_error": q.get("why")})
                geo_draw = None
        else:
            geo_draw = None
            out["measure_error"] = "no depth available now"
        overlay = _overlay(img.jpeg, masks, k, pixels, cam, geo_draw)
        if overlay is not None:
            self.state.pending_recall = list(self.state.pending_recall) + [
                Image(f"measure_object {name or out.get('object', '')} (ego_camera)", overlay, img.width, img.height)]
        return out

    # ── measuring in a wrist camera ─────────────────────────────────────────────

    MAX_FEATURES = 1500            # per view, strongest first
    WRIST_BASELINE_M = 0.03        # two wrist views this far apart (camera centres) can be triangulated

    def _measure_wrist(self, snap, camera: str, name: str, pixels, candidate: int, want_id: int | None) -> dict[str, Any]:
        """An object segmented in a wrist image. 3D from (A) the head camera's depth points that fall inside the wrist
        mask and are the nearest surface along the wrist camera's view, when the head camera sees it; else (B) a
        second wrist view of the same name from a camera position at least 3 cm away (feature points matched inside
        the two masks, triangulated); else only the direction of its centre from the camera (distance unknown), and
        this view is kept for the next measurement."""
        from we_harness import shape
        from we_harness.actions import _overlay
        from we_harness.types import Image

        cam = snap.cameras.get(camera)
        img = next((i for i in snap.images if i.camera == camera), None)
        if cam is None or img is None:
            return {"ok": False, "error": f"no {camera} image now"}
        seg1, _ = self._segmenter()
        try:
            seg = seg1(img.jpeg, pixels)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"segmentation unavailable ({type(e).__name__}: {e})"}
        masks, scores = seg["masks"], seg["scores"]
        if not len(masks):
            return {"ok": False, "error": f"nothing segmented at those pixels in {camera}"}
        inside = [all(m[int(round(v)), int(round(u))] for u, v in pixels
                      if 0 <= int(round(v)) < m.shape[0] and 0 <= int(round(u)) < m.shape[1]) for m in masks]
        seg_warn = None
        if candidate:
            k = candidate - 1
            if not 0 <= k < len(masks):
                return {"ok": False, "error": f"candidate must be 1..{len(masks)}"}
        else:
            k, seg_warn = _choose_mask(masks, scores, pixels)
        mask = masks[k]
        out: dict[str, Any] = {"camera": camera, "segmentation": {
            "candidates": [{"candidate": i + 1, "score": scores[i], "area_px": int(masks[i].sum()),
                            "contains_your_pixels": inside[i]} for i in range(len(masks))],
            "chosen": k + 1, "overlay": "attached to the next observation", **({"warning": seg_warn} if seg_warn else {})}}
        T = np.asarray(cam.T_world_optical, float)
        tf = self._table_fn()
        f, method, why_not = None, None, []
        # A: the head camera's depth inside the wrist mask, nearest surface first along the wrist camera's rays
        dep = getattr(self.backend, "ego_depth", lambda: None)()
        if dep is None:
            why_not.append("no head-camera depth now")
        else:
            Pm, zc = _points_in_view_mask(dep.points(step=1), cam, mask)
            if len(Pm):
                above = (Pm[:, 2] - np.array([tf(x, y) for x, y in Pm[:, :2]])) > 0.004
                Pm, zc = Pm[above], zc[above]
            if len(Pm) >= 30:
                fa = shape.from_object_points(Pm, zc, tf)
                if fa.get("ok"):
                    f, method = fa, f"the head camera's depth inside the {camera} mask ({fa['points']} points)"
                    f["coverage"] = round(_mask_coverage(mask, fa["_points"], cam), 2)
                else:
                    why_not.append(fa.get("why", "head-camera depth inconsistent"))
            else:
                why_not.append(f"the head camera sees little of it ({len(Pm)} depth points fall in the {camera} mask)")
        # B: triangulate with an earlier wrist view of the same name
        views = self.wrist_views
        key = name or (f"#{want_id}" if want_id else "")
        here = self._wrist_view(img.jpeg, mask, cam)
        if f is None and key and key in views:
            prev = views[key]
            base = float(np.linalg.norm(np.asarray(prev["T"])[:3, 3] - T[:3, 3]))
            if base < self.WRIST_BASELINE_M:
                why_not.append(f"the earlier {prev['camera']} view of `{key}` was taken {base * 100:.1f} cm from this one "
                               f"(needs {self.WRIST_BASELINE_M * 100:.0f} cm)")
            else:
                tri = _triangulate_views(prev, here)
                if tri.get("ok"):
                    # on the object: inside both masks (not the widened band the features come from, where the
                    # background near its outline may be) and above the table.
                    P3 = tri["points"]
                    h3 = P3[:, 2] - np.array([tf(x, y) for x, y in P3[:, :2]])
                    on = (h3 > 0.004) & _in_mask(P3, here["cam"], here["mask"]) & _in_mask(P3, prev["cam"], prev["mask"])
                    if on.sum() < 8:
                        tri = {"ok": False, "why": f"only {int(on.sum())} triangulated points lie on the object in both views",
                               "centre": tri["centre"], "ray_gap_m": tri["ray_gap_m"]}
                if tri.get("ok"):
                    P3, h3 = P3[on], h3[on]
                    fb = shape.principal_frame(P3)
                    fb.update(ok=True, _points=P3, points=int(len(P3)), component_fraction=1.0, inlier_fraction=1.0,
                              coverage=round(min(_hull_coverage(mask, P3, cam), _hull_coverage(prev["mask"], P3, prev["cam"])), 2),
                              top_over_table_m=float(np.percentile(h3, 99)), bottom_over_table_m=float(np.percentile(h3, 1)))
                    f = fb
                    method = (f"two wrist views ({prev['camera']} at decision {prev['decision']}, {camera} now) "
                              f"{base * 100:.1f} cm apart: {len(P3)} matched points, median reprojection "
                              f"{tri['reproj_px']:.1f} px. Points come from matched texture; a repeated pattern (threads, "
                              f"a mesh, bristles, stripes) can be matched one repeat off, which shifts those points "
                              f"along the view by up to a few cm")
                else:
                    why_not.append(tri.get("why", "the two views did not match"))
                    if tri.get("ray_gap_m", 1.0) < 0.02 and not _touches_edge(mask) and not _touches_edge(prev["mask"]):
                        out["rough_centre"] = {"at": _r(tri["centre"]), "how": "where the rays through the two masks' "
                                               "centroids pass closest (no surface measured; centroids of two views are "
                                               "not the same point of the object, so this is rough)"}
        # With few wrist matches, compare the rays at the estimated resting height.
        if f is None or (method or "").startswith("two wrist views") and f.get("points", 0) < 20:
            known = self.state.objects.get(want_id or self.state.names.get(name, -1)) if (want_id or name) else None
            h_known = None if not known or known.get("top_over_table_m") is None else float(known["top_over_table_m"]) / 2
            est = {}
            for label, v in (("this view", here), *((("the earlier view", views[key]),) if key and key in views else ())):
                xyz, h = _on_table_point(v, tf, h_known)
                if xyz is not None:
                    est[label] = {"at": _r(xyz), "height_used_m": round(h, 3)}
            if est:
                pts_ = [np.asarray(e["at"], float) for e in est.values()]
                out["on_table_estimate"] = {
                    **est, **({"apart_mm": round(float(np.linalg.norm(pts_[0] - pts_[1])) * 1000, 1)} if len(pts_) == 2 else {}),
                    "how": ("where the ray through the mask's centre meets the plane at the object's resting height over the "
                            "table: " + ("half its measured top height" if h_known is not None else
                                         "half its width in the image at that distance (a round thing lying on the "
                                         "table)") + "; valid only for something resting on the table")}
        here["decision"] = self.decision
        if key:
            views[key] = here
        geo_draw = None
        if f is not None:
            Pk = f["_points"]
            hk = Pk[:, 2] - np.array([tf(x, y) for x, y in Pk[:, :2]])
            up = shape.upright_frame(Pk, hk)
            geo = {"method": method,
                   "upright_frame": {"footprint_centre": _r(up["footprint_centre"]), "long_axis": _r(up["long_axis"], 2),
                                     "long_extent_m": round(up["long_extent_m"], 3), "short_axis": _r(up["short_axis"], 2),
                                     "short_extent_m": round(up["short_extent_m"], 3),
                                     "height_over_table_m": round(up["height_m"], 3), "yaw_deg": round(up["yaw_deg"], 1)},
                   "free_3d": shape.describe(f),
                   "top_over_table_m": round(f["top_over_table_m"], 3),
                   "bottom_over_table_m": round(f["bottom_over_table_m"], 3), "depth_points": f["points"],
                   "quality": {"coverage": f["coverage"], "inlier_fraction": f["inlier_fraction"],
                               "component_fraction": f["component_fraction"]},
                   "note": "from the surfaces these cameras see: a side they do not see is not in the extents"}
            cut = _touches_edge(mask)
            if cut:
                geo["cut_by_the_image_edge"] = (f"the object runs out of {camera}'s image: the extents and the centre "
                                                f"are of the part in view")
            reliable = f["points"] >= 30 and not cut and all(f[kk] >= v for kk, v in self.MEASURE_MIN.items())
            oid = want_id or (self.state.names.get(name) if name else None) or \
                self._match_id(Pk, geo["free_3d"]["centre"], geo, name)
            shared = self._shared_with(Pk, oid if oid is not None else self.state.next_id)
            oid = self._register(oid, name, geo, Pk, reliable)
            if shared:
                out["shares_the_place_of"] = shared
            c = np.asarray(geo["free_3d"]["centre"], float)
            axes = [np.asarray(geo["free_3d"][f"{n}_axis"], float) for n in ("longest", "middle", "thinnest")]
            out.update({"object": f"#{oid}" + (f" `{self.state.objects[oid]['name']}`" if self.state.objects[oid].get("name") else ""),
                        "measured": geo, "reliable": reliable, **self._relative_to_hands(snap, Pk, c, axes)})
            dq, dwhy = _direction_quality(mask, int(f["points"]), geo, _robot_mask(cam, self._robot_points(stride=4),
                                                                                    *np.asarray(mask).shape))
            out["direction_reliable"] = dq
            if not dq:
                out["direction_note"] = dwhy
            if name:
                self.state.points[name] = c
            geo_draw = {"_centre": c, "_axes": axes,
                        "_extents": [geo["free_3d"][f"{n}_extent_m"] for n in ("longest", "middle", "thinnest")]}
        else:
            out.update({"measured": None, "reliable": False,
                        "direction_from_camera": _r(here["ray"], 3), "camera_position": _r(T[:3, 3]),
                        "distance": "unknown",
                        "why": why_not + ([f"this view is kept: measuring `{key}` again in a wrist camera from a hand "
                                           f"position at least {self.WRIST_BASELINE_M * 100:.0f} cm away triangulates it"]
                                          if key else ["give a name to keep this view for a second one"])})
        overlay = _overlay(img.jpeg, masks, k, pixels, cam, geo_draw)
        if overlay is not None:
            self.state.pending_recall = list(self.state.pending_recall) + [
                Image(f"measure_object {name or out.get('object', '')} ({camera})", overlay, img.width, img.height)]
        return out

    @property
    def wrist_views(self) -> dict:
        v = getattr(self, "_wrist_views", None)
        if v is None:
            v = self._wrist_views = {}
        return v

    MAX_KEPT_VIEWS = 6             # wrist views carried in the exported state (the latest ones)

    def export_wrist_views(self) -> dict:
        """The kept wrist views as JSON (camera pose and intrinsics, features, the mask as packed bits of its bounding
        box), the latest MAX_KEPT_VIEWS of them."""
        import base64

        out = {}
        items = sorted(self.wrist_views.items(), key=lambda kv: kv[1].get("decision") or 0)[-self.MAX_KEPT_VIEWS:]
        for key, v in items:
            m = np.asarray(v["mask"], bool)
            ys, xs = np.nonzero(m)
            box = [int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1] if len(xs) else [0, 0, 0, 0]
            crop = m[box[0]:box[1], box[2]:box[3]]
            des = v.get("des")
            des_arr = None if des is None else np.asarray(des, np.float32)
            as_u8 = des_arr is not None and des_arr.size > 0 and np.all(des_arr == np.round(des_arr)) and des_arr.min() >= 0 and des_arr.max() <= 255
            cam = v["cam"]
            out[key] = {"camera": v["camera"], "T": v["T"], "K": v["K"], "dist": v["dist"], "decision": v.get("decision"),
                        "ray": np.asarray(v["ray"], float).tolist(), "kp": np.round(np.asarray(v["kp"], float), 2).tolist(),
                        "des": None if des_arr is None else base64.b64encode(
                            (des_arr.astype(np.uint8) if as_u8 else des_arr.astype(np.float16)).tobytes()).decode(),
                        "des_dtype": None if des_arr is None else ("uint8" if as_u8 else "float16"),
                        "des_shape": None if des_arr is None else list(des_arr.shape),
                        "mask_shape": list(m.shape), "mask_box": box,
                        "mask_bits": base64.b64encode(np.packbits(crop.ravel()).tobytes()).decode(),
                        "cam_wh": [int(cam.width), int(cam.height)]}
        return out

    def import_wrist_views(self, d: dict) -> None:
        """The wrist views of an exported state, back in the form a later view triangulates with."""
        import base64

        from we_harness.backends.base import Camera

        views = self.wrist_views
        for key, v in (d or {}).items():
            try:
                H, W = v["mask_shape"]
                y0, y1, x0, x1 = v["mask_box"]
                bits = np.unpackbits(np.frombuffer(base64.b64decode(v["mask_bits"]), np.uint8))
                m = np.zeros((H, W), bool)
                m[y0:y1, x0:x1] = bits[:(y1 - y0) * (x1 - x0)].reshape(y1 - y0, x1 - x0).astype(bool)
                des = None
                if v.get("des") is not None:
                    des = np.frombuffer(base64.b64decode(v["des"]), np.dtype(v["des_dtype"])).astype(np.float32)
                    des = des.reshape(v["des_shape"])
                w, h = v.get("cam_wh") or [W, H]
                cam = Camera(v["camera"], np.asarray(v["K"], float), np.asarray(v["dist"], float), int(w), int(h),
                             np.asarray(v["T"], float))
                views[key] = {"camera": v["camera"], "T": v["T"], "K": v["K"], "dist": v["dist"],
                              "kp": np.asarray(v["kp"], float).reshape(-1, 2), "des": des,
                              "ray": np.asarray(v["ray"], float), "mask": m, "cam": cam, "decision": v.get("decision")}
            except Exception:  # noqa: BLE001 - a view that cannot be read back is simply not kept
                continue

    @staticmethod
    def _wrist_view(jpeg: bytes, mask, cam) -> dict:
        """What a later view needs to triangulate with this one: the camera, the mask centroid's ray and the SIFT
        features inside the mask."""
        import cv2

        im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        m8 = mask.astype(np.uint8) * 255
        if m8.shape != im.shape:
            m8 = cv2.resize(m8, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        # every feature inside the mask, then the strongest MAX_FEATURES (SIFT's own nfeatures keeps the
        # best over the WHOLE image before the mask, which left 46 of ~1000 on a textured surface)
        sift = cv2.SIFT_create(nfeatures=0, contrastThreshold=0.02)
        kp, des = sift.detectAndCompute(im, cv2.dilate(m8, np.ones((7, 7), np.uint8)))
        if kp and len(kp) > SceneTools.MAX_FEATURES:
            top = np.argsort([-k.response for k in kp])[: SceneTools.MAX_FEATURES]
            kp, des = [kp[i] for i in top], des[top]
        ys, xs = np.nonzero(mask)
        cuv = np.array([[xs.mean(), ys.mean()]]) if len(xs) else np.array([[cam.width / 2, cam.height / 2]])
        und = cv2.undistortPoints(cuv.reshape(-1, 1, 2).astype(np.float64), np.asarray(cam.K, float),
                                  np.asarray(cam.distortion, float)).reshape(-1, 2)
        T = np.asarray(cam.T_world_optical, float)
        ray = T[:3, :3] @ np.r_[und[0], 1.0]
        return {"camera": cam.name, "T": T.tolist(), "K": np.asarray(cam.K, float).tolist(),
                "dist": np.asarray(cam.distortion, float).tolist(),
                "kp": np.array([k.pt for k in kp], float) if kp else np.zeros((0, 2)), "des": des,
                "ray": ray / np.linalg.norm(ray), "mask": np.asarray(mask, bool), "cam": cam}

    # ── scan_scene ───────────────────────────────────────────────────────

    def scan_scene(self, a: dict[str, Any] | None = None) -> dict[str, Any]:
        """Segment everything on the work area: prompts on the seen surfaces over the table, one mask each, the
        overlapping ones merged; each measured; ids kept for objects found where they were."""
        from we_harness.types import Image

        if self.hm is None:
            return {"ok": False, "error": "this backend has no depth camera"}
        snap = self.backend.snapshot(with_images=True)
        cam = snap.cameras.get("ego_camera")
        img = next((i for i in snap.images if i.camera == "ego_camera"), None)
        dep = getattr(self.backend, "ego_depth", lambda: None)()
        if cam is None or img is None or dep is None:
            return {"ok": False, "error": "no ego_camera image or depth now"}
        self.hm.update(dep, self._table_fn(), self.decision, self._robot_points())
        hm = self.hm
        cand = hm.visible & (np.nan_to_num(hm.top) > 0.01)
        ii, jj = np.nonzero(cand)
        if not len(ii):
            return {"ok": True, "objects": [], "note": "the head camera sees nothing standing on the work area"}
        tf = self._table_fn()
        p = np.c_[hm.xc[ii], hm.yc[jj], tf(hm.xc[ii], hm.yc[jj]) + hm.top[ii, jj]]
        uv = _project(cam, p)
        ok = np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
        uv, top = uv[ok], hm.top[ii, jj][ok]
        buckets: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
        for (u, v), t in zip(uv, top):
            key = (int(u // SCAN_GRID_PX), int(v // SCAN_GRID_PX))
            centre = np.array([(key[0] + 0.5) * SCAN_GRID_PX, (key[1] + 0.5) * SCAN_GRID_PX])
            d = float(np.linalg.norm(np.array([u, v]) - centre))
            if key not in buckets or d < buckets[key][0]:
                buckets[key] = (d, np.array([u, v]))
        prompts = [b[1].tolist() for b in sorted(buckets.values(), key=lambda b: b[0])]
        # and the local tops (a thing standing inside or on another, thinner than the grid, has its own top)
        from scipy import ndimage

        topm = np.where(cand, np.nan_to_num(hm.top), 0.0)
        peak = cand & (topm >= ndimage.maximum_filter(topm, size=max(3, int(0.04 / hm.res)))) & (topm > 0.02)
        pi, pj = np.nonzero(peak)
        if len(pi):
            pk = _project(cam, np.c_[hm.xc[pi], hm.yc[pj], tf(hm.xc[pi], hm.yc[pj]) + hm.top[pi, pj] - 0.005])
            good = np.isfinite(pk).all(1) & (pk[:, 0] >= 0) & (pk[:, 0] < cam.width) & (pk[:, 1] >= 0) & (pk[:, 1] < cam.height)
            prompts = [q.tolist() for q in pk[good]] + prompts
        # flat things (a lid, a coaster; an 8 mm lid had no prompt): surfaces just over the table, too
        # low for `cand`, where many cells of a 12.5 mm window are over it (depth noise alone lifts scattered cells);
        # one prompt per such patch, before the grid's
        low = hm.visible & (np.nan_to_num(hm.top) > 0) & ~cand
        dense = (ndimage.uniform_filter(low.astype(float), size=5) >= 0.3) & hm.visible
        lab, n_lab = ndimage.label(dense)
        if n_lab:
            sizes = np.asarray(ndimage.sum(dense, lab, range(1, n_lab + 1)))
            flat_xy = []
            for k in (np.argsort(-sizes)[: SCAN_MAX_FLAT] + 1):
                if sizes[k - 1] < SCAN_FLAT_MIN_CELLS:
                    break
                ci, cj = np.nonzero(lab == k)
                t = int(np.argmin((ci - ci.mean()) ** 2 + (cj - cj.mean()) ** 2))
                flat_xy.append((hm.xc[ci[t]], hm.yc[cj[t]]))
            if flat_xy:
                fx, fy = np.array(flat_xy).T
                fk = _project(cam, np.c_[fx, fy, np.broadcast_to(np.asarray(tf(fx, fy), float), fx.shape) + 0.004])
                good = np.isfinite(fk).all(1) & (fk[:, 0] >= 0) & (fk[:, 0] < cam.width) & (fk[:, 1] >= 0) & (fk[:, 1] < cam.height)
                prompts = [q.tolist() for q in fk[good]] + prompts
        prompts = prompts[:SCAN_MAX_PROMPTS]
        _, seg_many = self._segmenter()
        try:
            seg = seg_many(img.jpeg, prompts)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"segmentation unavailable ({type(e).__name__}: {e})"}
        H, W = seg["masks"][0].shape if seg["masks"] else (cam.height, cam.width)
        robot_mask = _robot_mask(cam, self._robot_points(stride=4), H, W)
        order = np.argsort(-np.asarray(seg["scores"]))
        kept: list[np.ndarray] = []
        for k in order:
            m = seg["masks"][k]
            area = int(m.sum())
            if area < 150 or area > 0.35 * H * W or seg["scores"][k] < 0.5:
                continue
            if robot_mask is not None and (m & robot_mask).sum() > 0.85 * area:
                continue                         # the robot itself (its depth points are left out anyway)
            if any((m & kk).sum() > 0.6 * min(area, int(kk.sum())) for kk in kept):
                continue
            kept.append(m)
        found, used = [], set()
        before = {oid: dict(o) for oid, o in self.state.objects.items()}
        for m in kept:
            # mostly table (the table itself, a shadow, a flat mat): not an object standing on it
            n_all = len(dep.points_in_mask(cam.K, cam.distortion, m)["points"])
            n_up = len(dep.points_in_mask(cam.K, cam.distortion, m, self._table_fn(), above_m=0.01)["points"])
            if n_all == 0 or (n_up < 0.3 * n_all and m.sum() > 0.04 * H * W):
                continue                         # (a small mask with see-through depth, e.g. a clear bottle, stays)
            geo, q, pts = self._geometry(snap, dep, m)
            if geo is None or (geo["top_over_table_m"] < 0.01 and not q.get("flat")) or (q.get("flat") and not q.get("raised")):
                continue                         # (a flat one counts when its depth stands out over the table around it)
            fc = geo["upright_frame"]["footprint_centre"]
            if not hm.cells_of(np.array([fc]))[2][0]:
                continue                         # beyond the work area (the room behind the table)
            reliable = all(q[kk] >= v for kk, v in self.MEASURE_MIN.items())
            c = geo["free_3d"]["centre"]
            oid = self._match_id(pts, c, geo)
            if oid in used:
                oid = None
            prev = before.get(oid) if oid is not None else None
            oid = self._register(oid, "", geo, pts, reliable)
            used.add(oid)
            up = geo["upright_frame"]
            entry = {"id": oid, **({"name": self.state.objects[oid]["name"]} if self.state.objects[oid].get("name") else {}),
                     "centre": c, "upright_frame": {k: up[k] for k in ("footprint_centre", "long_axis", "long_extent_m",
                                                                         "short_extent_m", "height_over_table_m", "yaw_deg")},
                     "free_3d_thinnest": {"axis": geo["free_3d"]["thinnest_axis"], "extent_m": geo["free_3d"]["thinnest_extent_m"]},
                     "bottom_over_table_m": geo["bottom_over_table_m"],
                     **({"open_top": geo["open_top"]} if "open_top" in geo else {}),
                     "quality": "reliable" if reliable else f"partial (coverage {q['coverage']}: hidden or cut off)"}
            if prev is None:
                entry["since_last_measurement"] = "new"
            else:
                d = float(np.linalg.norm(np.asarray(c) - np.asarray(prev["centre"])))
                entry["since_last_measurement"] = f"moved {d * 100:.1f} cm" if d > 0.01 else "in the same place (within 1 cm)"
            found.append((m, entry))
        missing = [f"#{oid}" + (f" `{o['name']}`" if o.get("name") else "") for oid, o in before.items() if oid not in used]
        for oid in before:
            if oid not in used:
                # Clear stale labels even in cells hidden during this scan.
                self.hm.label[self.hm.label == oid] = 0
        overlay = _scan_overlay(img.jpeg, [(m, e["id"]) for m, e in found])
        if overlay is not None:
            self.state.pending_recall = list(self.state.pending_recall) + [
                Image("scan_scene: objects and their ids (ego_camera)", overlay, img.width, img.height)]
        return {"ok": True, "objects": [e for _, e in found],
                **({"not_found_now": missing, "not_found_note": "moved away, hidden, or segmented differently"} if missing else {}),
                "segmentation": {"prompts": len(prompts), "masks_kept": len(kept), "seconds": seg.get("seconds")},
                "overlay": "attached to the next observation (each object's id on it)",
                "note": "sizes from the surfaces the head camera sees; give an object a name with measure_object "
                        "(object_id + name) to measure it more closely"}

    # ── assume and the clearance of a planned motion ─────────────────────

    def parse_assume(self, items) -> tuple[list[tuple[str, Any, str]], str]:
        """[(kind, key, side)]: ("object", id, side) for a measured object, ("point", name, side) for a located point
        (a thin thing held in the hand is often measured only in part; a point the model located on it,
        such as its tip, can then be carried in the report too)."""
        out = []
        for it in items or []:
            ref = it.get("object")
            side = HAND_KEYS.get(it.get("fixed_to"))
            if side is None:
                return [], "assume: fixed_to must be left_hand or right_hand"
            oid = self.resolve_object(ref)
            if oid is not None:
                if not len(self.state.objects[oid].get("points", [])):
                    return [], f"assume: #{oid} has no measured points; measure it first"
                out.append(("object", oid, side))
            elif isinstance(ref, str) and ref in self.state.points:
                out.append(("point", ref, side))
            else:
                return [], (f"assume: no measured object or located point `{ref}` (objects: {self._known()}; "
                            f"located points: {sorted(self.state.points) or 'none'})")
        return out, ""

    def _assumed_points(self, kind, key) -> np.ndarray:
        if kind == "object":
            return np.asarray(self.state.objects[key]["points"], float)
        return np.atleast_2d(np.asarray(self.state.points[key], float))

    def _assumed_words(self, kind, key) -> str:
        return f"`{self.object_words(key)}`" if kind == "object" else f"located point `{key}`"

    def clearance_of(self, rows, sides, assume=(), sample: int = 80) -> dict[str, Any] | None:
        """The clearance report of a planned motion. rows: [(q14 rad, {side: 20 hand joints rad})], the first being
        now. `sides`: the moving sides (their parts are the movers). `assume`: parse_assume's [(kind, key, side)]."""
        if self.hm is None:
            return None
        if self.hm.decision < 0:
            return {"note": "no clearance report: the head camera's depth has not been read (no map of the scene)"}
        b = self.backend
        body = getattr(b, "body", None)
        if body is None:
            return None
        idx = np.unique(np.linspace(0, len(rows) - 1, min(len(rows), sample)).round().astype(int))
        tcp0 = {side: b.tcp_of(side, rows[0][0]) for _, _, side in assume}
        from we_robot.body import part_name

        moved_rows = []
        ends: dict[tuple, np.ndarray] = {}
        for k in idx:
            q14, hands = rows[k]
            body._set({"left": q14[:7], "right": q14[7:]}, hands)
            movers: dict[str, list] = {}
            for n, e in body.bodies.items():
                if e["side"] in sides:
                    key = part_name(n) if len(sides) == 1 else f"{e['side']} {part_name(n)}"
                    movers.setdefault(key, []).append(body._world(n)[::3])
            row = {k_: np.vstack(v) for k_, v in movers.items()}
            for kind, key, side in assume:
                p0, r0 = tcp0[side]
                p1, r1 = b.tcp_of(side, q14)
                pts = self._assumed_points(kind, key)
                moved = (r1 * r0.inv()).apply(pts - p0) + p1
                row[f"{self._assumed_words(kind, key)} (assumed fixed to the {side} palm)"] = moved
                ends[(kind, key)] = moved.mean(0) if kind == "object" else moved[0]
            moved_rows.append(row)
        aps = S.clearance(self.hm, self._table_fn(), moved_rows, self.names_map(),
                          exclude_ids=[k for kind, k, _ in assume if kind == "object"])
        rep = S.report_lines(aps, self.hm)
        blind = S.blind_parts(self.hm, self._table_fn(), moved_rows)
        if blind:
            rep["unknown"] = blind
        if self.hm.decision != self.decision:
            rep["map_from_decision"] = self.hm.decision
        elif getattr(self, "_map_motions", None) is not None and self.state.motions != self._map_motions:
            # A preview in the same decision still uses the map captured before motion.
            rep["map_before_motion"] = ("the head camera's map is from before this decision's motion (it is read again "
                                        "for every observation): what that motion moved or uncovered is not in it")
        if assume:
            lines = []
            for kind, key, s_ in assume:
                if kind == "object":
                    since = (f"`{self.object_words(key)}` (measured at decision {self.state.objects[key]['measured_at']}, "
                             f"its measured points' centre ending at {_r(ends[(kind, key)])})")
                else:
                    since = f"located point `{key}` (from where it was located, ending at {_r(ends[(kind, key)])})"
                lines.append(f"by your assumption: {since} stays fixed to the {s_} palm during this motion (it follows "
                             f"the palm and wrist, not the fingers); anything since it was measured or located may have "
                             f"made it invalid")
            rep["assumed"] = lines
        return rep

    def wrist_vs_reference(self, snap, side) -> str | None:
        """Report whether the wrist could reach the table before the fingers. Measure how far the wrist's
        lowest part (arm links 6-7, the wrist camera
        mount and housing, the adapter) is below or above the posture's reference point and the lowest finger part.
        A geometric fact of the CAD model; None when the backend has no body model."""
        body = getattr(self.backend, "body", None)
        aj = (snap.extra or {}).get("arm_joints_deg")
        if body is None or not aj or side not in aj:
            return None
        try:
            from we_robot.body import is_hand_part, part_name

            body._set({s: np.radians(np.asarray(aj[s], float)) for s in SIDES},
                      {s: np.radians(np.asarray(snap.hand_deg[s], float)) for s in SIDES})
            low, low_part, fing = np.inf, None, np.inf
            for n, e in body.bodies.items():
                if e.get("side") != side:
                    continue
                pn = part_name(n)
                z = float(np.min(body._world(n)[:, 2]))
                if pn != "palm" and is_hand_part(n):
                    fing = min(fing, z)
                elif pn.startswith("wrist") or "camera" in pn or "adapter" in pn:
                    if z < low:
                        low, low_part = z, pn
            if low_part is None:
                return None
            # no_postures ablation: no posture reference point; the thumb-index midpoint the state lists
            no_post = getattr(self, "ablation", None) == "no_postures"
            ref = g.to_base(snap, side, self.reference_hand(side, "tip_midpoint" if no_post else "posture", snap)[0])
        except Exception:  # noqa: BLE001 - a fact for the state only
            return None
        d_ref = (low - float(ref[2])) * 100
        words = (f"with the hand turned as it is now, the wrist's lowest part, the {low_part}, is {abs(d_ref):.1f} cm "
                 f"{'below' if d_ref < 0 else 'above'} "
                 f"{'the thumb-index midpoint' if getattr(self, 'ablation', None) == 'no_postures' else 'the reference point'}")
        if np.isfinite(fing):
            d_f = (low - fing) * 100
            words += f" and {abs(d_f):.1f} cm {'below' if d_f < 0 else 'above'} the lowest finger part"
            if d_f < 0:
                words += " (going straight down, the wrist reaches a flat surface before the fingers)"
        return words

    def pads_near(self, snap, side) -> dict[str, str]:
        """Each finger pad of `side`: the nearest thing the head camera has seen (measured or not) within 10 cm, as
        last seen. Occluded cells retain their last observed values."""
        from we_harness import geometry as g

        if self.hm is None or self.hm.decision < 0:
            return {}
        try:
            pads = g.pad_points(snap, side)
        except Exception:  # noqa: BLE001 - a fact the report can do without
            return {}
        out = {}
        for f, p in pads.items():
            aps = [a for a in S.clearance(self.hm, self._table_fn(), [{f"{f} pad": np.asarray(p, float)[None, :]}],
                                          self.names_map(), report_m=0.10) if a.thing.kind != "unseen"]
            if not aps:
                out[f] = "nothing seen within 10 cm"
                continue
            a = min(aps, key=lambda a: a.dist)
            out[f] = (f"{a.dist * 100:.1f} cm from {S._thing_words(a)}" if a.dist >= 0 else
                      f"{-a.dist * 100:.1f} cm below the seen surface of {S._thing_words(a)}")
        return out

    def nearest_for_state(self, snap, per_hand: int = 3) -> dict[str, list[str]]:
        """For the observation: each hand's closest things now (within 10 cm), as facts."""
        if self.hm is None or self.hm.decision < 0 or getattr(self.backend, "body", None) is None:
            return {}
        q14 = np.r_[self.backend.arm_joints("left"), self.backend.arm_joints("right")]
        hands = {s: np.radians(snap.hand_deg[s]) for s in SIDES}
        out = {}
        from we_robot.body import part_name

        body = self.backend.body
        body._set({"left": q14[:7], "right": q14[7:]}, hands)
        from we_robot.body import is_hand_part

        for side in SIDES:
            movers: dict[str, list] = {}
            for n, e in body.bodies.items():
                if e["side"] == side and (is_hand_part(n) or "camera" in n.lower()):   # the hand and its camera
                    movers.setdefault(part_name(n), []).append(body._world(n)[::3])
            row = {k: np.vstack(v) for k, v in movers.items()}
            aps = [a for a in S.clearance(self.hm, self._table_fn(), [row], self.names_map(), report_m=0.10)
                   if a.thing.kind != "unseen"]
            best: dict[str, S.Approach] = {}
            for a in sorted(aps, key=lambda a: a.dist):
                best.setdefault(a.thing.key, a)
            out[side] = [(f"{S._thing_words(a)}: {a.mover} " + (f"{a.dist * 100:.1f} cm away" if a.dist >= 0 else
                          f"{-a.dist * 100:.1f} cm below its seen surface"))
                         for a in sorted(best.values(), key=lambda a: a.dist)[:per_hand]]
        return out


def _choose_mask(masks, scores, pixels, big_share: float = 0.15, big_ratio: float = 5.0,
                 ratio_share: float = 0.06) -> tuple[int, str | None]:
    """The candidate mask to use: one that does not cover a large part of the image (more than big_share of it, or
    both big_ratio times the smallest candidate and more than ratio_share of it: the table or the background) unless
    every candidate does, then prefer more supplied pixels inside, then the higher score. A whole
    object is often far larger than one of its parts among the candidates (a mug's handle 400 px, the mug 3000 px), so
    the ratio alone does not exclude it. (index, warning or None)."""
    n = len(masks)
    areas = [int(np.asarray(m, bool).sum()) for m in masks]
    hw = float(np.asarray(masks[0]).size) if n else 1.0
    small = min((a for a in areas if a > 0), default=1)
    big = [i for i in range(n) if areas[i] > big_share * hw
           or (n > 1 and areas[i] > big_ratio * small and areas[i] > ratio_share * hw)]

    def n_in(m):
        return sum(1 for u, v in pixels if 0 <= int(round(v)) < m.shape[0] and 0 <= int(round(u)) < m.shape[1]
                   and m[int(round(v)), int(round(u))])
    inside = [n_in(np.asarray(m, bool)) for m in masks]
    k = max(range(n), key=lambda i: (i not in big, inside[i], scores[i]))
    notes = []
    if big and k not in big:
        notes.append(", ".join(f"candidate {i + 1} ({100 * areas[i] / hw:.0f}% of the image)" for i in big)
                     + (" cover" if len(big) > 1 else " covers") + " a large part of the image and far more than the "
                     "smallest candidate (the table or the background, most likely); not chosen")
    elif k in big:
        notes.append(f"the chosen mask covers {100 * areas[k] / hw:.0f}% of the image: probably the table or the "
                     f"background, not one object")
    if inside[k] < len(pixels):
        notes.append(f"{len(pixels) - inside[k]} of your {len(pixels)} pixels lie outside the chosen mask (off the object?)")
    return k, ("; ".join(notes) if notes else None)


def _robot_hides(mask, robot_mask, hidden_share: float = 0.15) -> tuple[bool, float]:
    """(whether the robot hides part of the object, the share of its outline that borders the robot)."""
    import cv2

    m = np.asarray(mask, bool)
    if robot_mask is None or not m.any():
        return False, 0.0
    ring = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~m
    edge = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~m
    rm = cv2.dilate(np.asarray(robot_mask, np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    share = float((edge & rm).sum()) / max(1, int(edge.sum()))
    return share > hidden_share or float((ring & rm).sum()) / max(1, int(ring.sum())) > 2 * hidden_share, share


def _direction_quality(mask, n_points: int, geo: dict, robot_mask=None, min_px: int = 1500, min_points: int = 150,
                       hidden_share: float = 0.15, round_ratio: float = 1.15) -> tuple[bool, str | None]:
    """Whether a measured object's DIRECTION (its axes, the upright frame's yaw) can be trusted, apart from its centre
    when visibility is limited. Return (ok, why)."""
    m = np.asarray(mask, bool)
    area = int(m.sum())
    why = []
    if area < min_px:
        why.append(f"only {area} px of it are seen")
    if n_points < min_points:
        why.append(f"only {n_points} depth points")
    if robot_mask is not None and area:
        hidden, share = _robot_hides(m, robot_mask, hidden_share)
        if hidden:
            why.append(f"the robot hides part of it ({100 * share:.0f}% of its outline borders the robot), so the part "
                       f"seen may not show its true shape")
    try:
        up = geo["upright_frame"]
        if up["short_extent_m"] > 0 and up["long_extent_m"] / up["short_extent_m"] < round_ratio:
            why.append(f"its footprint is nearly as wide as long ({100 * up['long_extent_m']:.1f} x "
                       f"{100 * up['short_extent_m']:.1f} cm), so the long axis and yaw are not well defined")
    except Exception:  # noqa: BLE001
        pass
    if not why:
        return True, None
    return False, ("the axes and the yaw may be off by tens of degrees (the centre is less affected): " + "; ".join(why)
                   + "; measure it again with more of it in view, or from another camera")


def _on_table_point(view: dict, table_fn, h: float | None = None) -> tuple[np.ndarray | None, float]:
    """Where a wrist view's ray through its mask centre meets the plane at height h over the table; h None: half the
    object's width in the image at that distance (iterated). (point or None, h used)."""
    T = np.asarray(view["T"], float)
    o, d = T[:3, 3], np.asarray(view["ray"], float)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    zc = T[:3, 2]
    m = np.asarray(view["mask"], bool)
    fx = float(np.asarray(view["K"], float)[0, 0])
    diam_px = 2.0 * float(np.sqrt(max(int(m.sum()), 1) / np.pi))
    hh = 0.0 if h is None else float(h)
    p = None
    for _ in range(4):
        t = None
        x, y = o[0], o[1]
        for _ in range(4):                               # the table plane may slope: re-read it where the ray lands
            zt = float(table_fn(x, y)) + hh
            if abs(d[2]) < 1e-6:
                return None, hh
            t = (zt - o[2]) / d[2]
            x, y = o[0] + t * d[0], o[1] + t * d[1]
        if t is None or t <= 0:
            return None, hh
        p = o + t * d
        if h is not None:
            break
        depth = float((p - o) @ zc)
        hh = 0.5 * diam_px * depth / fx
    return p, hh


FLAT_TOP_M = 0.015   # an object lower than this over the table is measured by its outline
FLAT_MIN_PX = 250    # ... when its mask has at least this many pixels (a blueberry: 93 px; an 85 mm lid mid-table: ~1370)


def _flat_outline(cam, mask, z_table: float, height: float, res: float = 0.001) -> dict | None:
    """The footprint of a flat object from its colour mask's outline. The camera sees a prism of `height` standing on
    the table, whose image is the union of its footprint at every height in between: the outline's rays met with the
    table plane give the footprint stretched away from the camera, met with the top plane stretched toward it; their
    overlap is the footprint (exact for a convex one). Centre, long/short axes (x-y) and extents (full, on a `res`
    grid), yaw, the footprint cells (x-y), and the largest piece's share of the overlap. None without a usable
    outline."""
    import cv2

    m = np.asarray(mask, bool)
    vs, us = np.nonzero(m)
    if len(us) < 20:
        return None
    u0, v0 = max(0, us.min() - 2), max(0, vs.min() - 2)
    crop = m[v0:vs.max() + 3, u0:us.max() + 3].astype(np.uint8)
    up = 4                       # the contour runs through boundary pixel centres: 1/(2*up) px inside the edge
    big = cv2.resize(crop, (crop.shape[1] * up, crop.shape[0] * up), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
    c = c[np.linspace(0, len(c) - 1, min(len(c), 480)).astype(int)]
    pix = np.c_[(c[:, 0] + 0.5) / up - 0.5 + u0, (c[:, 1] + 0.5) / up - 0.5 + v0]
    polys = []
    for z in (z_table, z_table + max(0.0, height)):
        pts = []
        for p in pix:
            r = g.pixel_on_plane(cam, p, [0.0, 0.0, z], [0.0, 0.0, 1.0])
            if not r["ok"]:
                return None
            pts.append(r["xyz"][:2])
        polys.append(np.asarray(pts))
    allp = np.vstack(polys)
    lo = allp.min(0) - 2 * res
    n = np.ceil((allp.max(0) + 2 * res - lo) / res).astype(int)
    if n.max() > 1500:           # over 1.5 m: not a thing on the table
        return None
    grids = []
    for P in polys:
        gr = np.zeros((n[1], n[0]), np.uint8)              # rows y, columns x
        q = np.round((P - lo) / res * 16 - 8).astype(np.int32)   # cell centres at (i + 0.5) * res; shift=4 for 1/16
        cv2.fillPoly(gr, [q.reshape(-1, 1, 2)], 1, lineType=cv2.LINE_8, shift=4)
        grids.append(gr)
    both = (grids[0] & grids[1]).astype(np.uint8)
    k, lab, stats, _ = cv2.connectedComponentsWithStats(both, connectivity=8)
    if k < 2:
        return None
    big_k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big_k, cv2.CC_STAT_AREA] < 4:
        return None
    jj, ii = np.nonzero(lab == big_k)
    cells = lo + (np.c_[ii, jj] + 0.5) * res
    c0 = cells.mean(0)
    _, _, vt = np.linalg.svd(cells - c0, full_matrices=False)
    proj = (cells - c0) @ vt.T
    lo_p, hi_p = proj.min(0), proj.max(0)
    ext = hi_p - lo_p + res
    order = np.argsort(-ext)
    a, ext = vt[order], ext[order]
    centre = c0 + ((lo_p + hi_p) / 2)[order] @ a
    a0 = a[0] if (a[0][0] > 1e-9 or (abs(a[0][0]) <= 1e-9 and a[0][1] > 0)) else -a[0]
    stride = max(1, int(round(0.0025 / res)))              # stored on the map's 2.5 mm grid
    keep = (ii % stride == 0) & (jj % stride == 0)
    return {"centre": centre, "long_axis": a0, "short_axis": np.array([-a0[1], a0[0]]), "long_extent_m": float(ext[0]),
            "short_extent_m": float(ext[1]), "yaw_deg": float(np.degrees(np.arctan2(a0[1], a0[0]))),
            "cells": cells[keep] if keep.sum() >= 4 else cells,
            "component_fraction": round(float(stats[big_k, cv2.CC_STAT_AREA]) / max(1, int(both.sum())), 2)}


def _raised_over_ring(dep, cam, mask, tf, h: np.ndarray) -> bool:
    """Whether the depth inside a mask stands out over the table around it (a ring a few pixels out): a lid's rim does,
    a patch of table texture or a shadow does not. Depth noise is the ring's own: the threshold is its 90th percentile
    plus 2 mm, and the mask must have clearly more of its points over it than the ring."""
    import cv2

    m = np.asarray(mask, bool).astype(np.uint8)
    ring = (cv2.dilate(m, np.ones((19, 19), np.uint8)) > 0) & ~(cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0)
    R = dep.points_in_mask(cam.K, cam.distortion, ring)["points"]
    hr = R[:, 2] - np.array([tf(x, y) for x, y in R[:, :2]]) if len(R) else np.zeros(0)
    thr = max(0.004, float(np.percentile(hr, 90)) + 0.002) if len(hr) >= 30 else 0.004
    frac_ring = float((hr > thr).mean()) if len(hr) >= 30 else 0.0
    frac = float((h > thr).mean()) if len(h) else 0.0
    return frac >= max(0.08, 3.0 * frac_ring)


def _small_object_note(geo: dict) -> str | None:
    """Describe depth uncertainty for small objects whose pixels may include the supporting surface."""
    try:
        ext = [float(geo["free_3d"][f"{n}_extent_m"]) for n in ("longest", "middle")]
    except Exception:  # noqa: BLE001
        return None
    if max(ext) >= 0.03:
        return None
    return (f"a small object (about {100 * max(ext):.1f} cm): the head camera sees it with few pixels and depth points, "
            f"some of which may lie on the table around it, so its centre here can be off by 1-1.5 cm; two wrist-camera "
            f"views (measure_object in a wrist camera, under the same name, from hand positions at least 3 cm apart) "
            f"measure it from close up")


def _head_camera_corrected(geo: dict, cam) -> dict | None:
    """The measured centre and visible extents with the head camera's average biases removed, as the system prompt and
    the tool description state them: the depth sees only the facing surfaces, so the centre lies
    about g.HEAD_CENTRE_BIAS_M toward the camera, and the mask's and the depth's edges make visible extents about
    g.HEAD_EXTENT_BIAS_M wider. Facts beside the raw values, which stay as measured."""
    try:
        o = np.asarray(cam.T_world_optical, float)[:3, 3]
        f3 = geo["free_3d"]
        up = geo["upright_frame"]
        c = np.asarray(f3["centre"], float)
        d = c - o
        d = d / max(float(np.linalg.norm(d)), 1e-9)
        fc = np.asarray(up["footprint_centre"], float)
        dh = fc[:2] - o[:2]
        dh = dh / max(float(np.linalg.norm(dh)), 1e-9)
        fc2 = fc.copy()
        fc2[:2] = fc[:2] + g.HEAD_CENTRE_BIAS_M * dh
        ext = lambda e: round(max(0.0, float(e) - g.HEAD_EXTENT_BIAS_M), 3)  # noqa: E731
        # only extents the head camera sees across, edge to edge in its image, read wider: the
        # upright footprint's two, and of the free-3D axes those within 30 deg of horizontal (an upright object's
        # longest axis is its height, which the mask's side edges do not widen)
        flat = {n: abs(float(np.asarray(f3[f"{n}_axis"], float)[2])) < 0.5 for n in ("longest", "middle", "thinnest")}
    except Exception:  # noqa: BLE001 - facts only
        return None
    cm, mm = g.HEAD_CENTRE_BIAS_M * 1000, g.HEAD_EXTENT_BIAS_M * 1000
    free = {f"{n}_extent_m": ext(f3[f"{n}_extent_m"]) for n in ("longest", "middle") if flat[n]}
    corrected = ["footprint long and short"] + [n for n in ("longest", "middle") if flat[n]]
    return {"centre": _r(c + g.HEAD_CENTRE_BIAS_M * d), "footprint_centre": _r(fc2),
            "long_extent_m": ext(up["long_extent_m"]), "short_extent_m": ext(up["short_extent_m"]), **free,
            "extents_corrected": corrected,
            "note": (f"`measured` holds the raw values as the depth gives them; these are the same with the head camera's "
                     f"average biases removed: the centres moved {cm:g} mm away from the camera along its view (the far "
                     f"side is not seen), and the extents it sees across ({', '.join(corrected)}) {mm:g} mm narrower "
                     f"(the mask's and the depth's edges); the other extents and the heights as measured. The real "
                     f"offsets vary with the object's shape and surface")}


def _thin_or_slanted_note(geo: dict, q: dict, thin_m: float = 0.02) -> str | None:
    """For a thin or slanted object: the head
    camera's depth points may all lie on the side facing the camera. Facts, with the option of
    a known plane (`locate` with `plane`)."""
    try:
        f3 = geo["free_3d"]
        mid = float(f3["middle_extent_m"])
        long_ax = np.asarray(f3["longest_axis"], float)
        tilt = float(np.degrees(np.arcsin(min(1.0, abs(long_ax[2]) / max(float(np.linalg.norm(long_ax)), 1e-9)))))
        cov = float(q.get("coverage", 1.0))
    except Exception:  # noqa: BLE001
        return None
    why = []
    if mid < thin_m:
        why.append(f"it is thin ({mid * 100:.1f} cm across its middle axis)")
    if 15.0 <= tilt <= 75.0 and mid < 0.04:
        why.append(f"its long axis is slanted {tilt:.0f} deg from the table")
    if cov < 0.5:
        why.append(f"the depth points cover only {cov:.0%} of its image mask")
    if not why:
        return None
    return ("; ".join(why) + f": the head camera's depth points may lie only on the side of it that faces the camera, so "
            f"the centre may be off by up to about its width ({max(mid, 0.0) * 100:.1f} cm) toward the camera; a pixel "
            f"on it in a wrist camera from close up, intersected with a plane it is known to lie on (`locate` with "
            f"`plane`), or two wrist views, measure it from nearer")


def _project(cam, pts: np.ndarray) -> np.ndarray:
    import cv2

    T = np.linalg.inv(np.asarray(cam.T_world_optical, float))
    pc = pts @ T[:3, :3].T + T[:3, 3]
    out = np.full((len(pts), 2), np.nan)
    front = pc[:, 2] > 0.05
    if front.any():
        uv, _ = cv2.projectPoints(pc[front].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(cam.K, float),
                                  np.asarray(cam.distortion, float))
        out[front] = uv.reshape(-1, 2)
    return out


def _robot_mask(cam, pts, H, W) -> np.ndarray | None:
    import cv2

    if pts is None or not len(pts):
        return None
    uv = _project(cam, pts)
    ok = np.isfinite(uv).all(1)
    m = np.zeros((H, W), np.uint8)
    u = np.round(uv[ok, 0]).astype(int)
    v = np.round(uv[ok, 1]).astype(int)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    m[v[inb], u[inb]] = 1
    return cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0


def _scan_overlay(jpeg: bytes, items) -> bytes | None:
    try:
        import cv2

        im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        cols = [(60, 200, 60), (40, 160, 255), (255, 120, 40), (200, 60, 200), (60, 220, 220), (220, 220, 60)]
        for k, (m, oid) in enumerate(items):
            mm = m.astype(np.uint8)
            if mm.shape[:2] != im.shape[:2]:
                mm = cv2.resize(mm, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
            col = cols[k % len(cols)]
            tint = im.copy()
            tint[mm > 0] = (0.55 * im[mm > 0] + 0.45 * np.array(col)).astype(np.uint8)
            im = tint
            cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cs, -1, col, 2)
            ys, xs = np.nonzero(mm)
            if len(xs):
                c = (int(np.median(xs)), int(np.median(ys)))
                cv2.putText(im, f"#{oid}", c, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
                cv2.putText(im, f"#{oid}", c, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return enc.tobytes() if ok else None
    except Exception:  # noqa: BLE001 - an overlay is a convenience
        return None


def _triangulate_views(a: dict, b: dict, max_reproj_px: float = 3.0, min_angle_deg: float = 2.0,
                       epi_px_max: float = 3.0) -> dict:
    """3D points of an object seen in two wrist views (camera poses known): SIFT features inside both masks matched
    along the epipolar lines the poses give (ratio test, mutual), triangulated, kept when they reproject within max_reproj_px in both, lie in front of both cameras within
    1.2 m, their two rays meet at min_angle_deg or more, and their depth agrees with their 4 nearest neighbours' in
    the image (within 3 cm or 15 %).
    Also the point nearest both mask-centroid rays."""
    import cv2

    Ta, Tb = np.asarray(a["T"], float), np.asarray(b["T"], float)
    ca, cb = Ta[:3, 3], Tb[:3, 3]
    da, db = np.asarray(a["ray"]), np.asarray(b["ray"])
    w0 = ca - cb
    A, B, C, D, E = da @ da, da @ db, db @ db, da @ w0, db @ w0
    den = A * C - B * B
    if abs(den) > 1e-9:
        qa, qb = ca + da * ((B * E - C * D) / den), cb + db * ((A * E - B * D) / den)
        centre, gap = (qa + qb) / 2, float(np.linalg.norm(qa - qb))
    else:
        centre, gap = ca, 1.0
    if a["des"] is None or b["des"] is None or len(a["kp"]) < 8 or len(b["kp"]) < 8:
        return {"ok": False, "why": "too few features inside the masks to match the two views", "centre": centre, "ray_gap_m": gap}
    # guided by the known poses: a match must lie within epi_px of its epipolar line; then the ratio test among
    # those candidates and a mutual check (repeated texture along the line is rejected as ambiguous, not guessed)
    ua0 = cv2.undistortPoints(a["kp"].reshape(-1, 1, 2), np.asarray(a["K"]), np.asarray(a["dist"])).reshape(-1, 2)
    ub0 = cv2.undistortPoints(b["kp"].reshape(-1, 1, 2), np.asarray(b["K"]), np.asarray(b["dist"])).reshape(-1, 2)
    Tba = np.linalg.inv(Tb) @ Ta                         # camera a -> camera b
    R, t = Tba[:3, :3], Tba[:3, 3]
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
    xa = np.c_[ua0, np.ones(len(ua0))]
    xb = np.c_[ub0, np.ones(len(ub0))]
    lines = xa @ E.T                                     # epipolar lines in b (normalised coordinates)
    epi = np.abs(xb @ lines.T).T / np.maximum(np.linalg.norm(lines[:, :2], axis=1), 1e-12)[:, None]
    epi_px = epi * float(np.asarray(b["K"])[0, 0])
    da = np.asarray(a["des"], np.float32)
    db_ = np.asarray(b["des"], np.float32)
    D = np.sqrt(np.maximum((da ** 2).sum(1)[:, None] + (db_ ** 2).sum(1)[None, :] - 2 * da @ db_.T, 0))
    D[epi_px > epi_px_max] = np.inf
    order = np.argsort(D, axis=1)
    best, second = order[:, 0], order[:, 1] if D.shape[1] > 1 else order[:, 0]
    rows = np.arange(len(D))
    d1, d2 = D[rows, best], D[rows, second]
    ok = np.isfinite(d1) & ((d1 < 0.75 * d2) | ~np.isfinite(d2))
    back = np.argmin(D, axis=0)                          # mutual: a's best in b has a as its best in a
    ok &= back[best] == rows
    ia, ib = rows[ok], best[ok]
    if len(ia) < 8:
        return {"ok": False, "why": f"only {len(ia)} features match unambiguously between the two views", "centre": centre, "ray_gap_m": gap}
    pa = a["kp"][ia]
    pb = b["kp"][ib]

    def P(view):
        T = np.linalg.inv(np.asarray(view["T"], float))
        return T[:3, :4]

    ua = cv2.undistortPoints(pa.reshape(-1, 1, 2), np.asarray(a["K"]), np.asarray(a["dist"])).reshape(-1, 2)
    ub = cv2.undistortPoints(pb.reshape(-1, 1, 2), np.asarray(b["K"]), np.asarray(b["dist"])).reshape(-1, 2)
    X = cv2.triangulatePoints(P(a), P(b), ua.T, ub.T)
    X = (X[:3] / X[3]).T
    keep = []
    errs = []
    for x, qa, qb in zip(X, pa, pb):
        e = []
        ok = True
        for view, q in ((a, qa), (b, qb)):
            T = np.linalg.inv(np.asarray(view["T"], float))
            pc = T[:3, :3] @ x + T[:3, 3]
            if pc[2] <= 0.02:
                ok = False
                break
            uv, _ = cv2.projectPoints(pc.reshape(1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(view["K"]), np.asarray(view["dist"]))
            e.append(float(np.linalg.norm(uv.reshape(2) - q)))
        keep.append(ok and max(e) <= max_reproj_px)
        errs.append(max(e) if ok else np.inf)
    keep = np.array(keep)
    # a point is only as good as the angle between its two rays (near-parallel rays reproject well at any depth)
    ra, rb = X - ca, X - cb
    cosang = np.sum(ra * rb, 1) / np.maximum(np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1), 1e-9)
    rng = np.minimum(np.linalg.norm(ra, axis=1), np.linalg.norm(rb, axis=1))
    keep &= (cosang < np.cos(np.radians(min_angle_deg))) & (rng > 0.03) & (rng < 1.2)
    if keep.sum() >= 8:
        # a wrong match that happens to fit the poses lands at a depth unlike its neighbours' in the image
        Tinv = np.linalg.inv(Ta)
        za = X @ Tinv[2, :3] + Tinv[2, 3]
        for _ in range(2):
            idx = np.flatnonzero(keep)
            if len(idx) < 8:
                break
            dpx = np.linalg.norm(pa[idx][:, None, :] - pa[idx][None, :, :], axis=2)
            np.fill_diagonal(dpx, np.inf)
            nb = np.argsort(dpx, axis=1)[:, :4]
            zn = np.median(za[idx][nb], axis=1)
            bad = np.abs(za[idx] - zn) > np.maximum(0.03, 0.15 * zn)
            if not bad.any():
                break
            keep[idx[bad]] = False
    if keep.sum() < 8:
        return {"ok": False, "why": f"only {int(keep.sum())} matched features triangulate consistently", "centre": centre, "ray_gap_m": gap}
    return {"ok": True, "points": X[keep], "reproj_px": float(np.median(np.array(errs)[keep])), "centre": centre, "ray_gap_m": gap}


def _points_in_view_mask(P: np.ndarray, cam, mask, bin_px: int = 6, behind_m: float = 0.02):
    """Points P (base frame) that project into `mask` in camera `cam` and are the nearest surface there (within
    behind_m of the closest point in their bin_px x bin_px image cell: what lies behind the object in that view
    is dropped), with their depths along that camera."""
    if P is None or not len(P):
        return np.zeros((0, 3)), np.zeros(0)
    uv = _project(cam, P)
    T = np.linalg.inv(np.asarray(cam.T_world_optical, float))
    z = P @ T[2, :3] + T[2, 3]
    H, W = mask.shape
    ok = np.isfinite(uv).all(1)
    u = np.full(len(P), -1)
    v = np.full(len(P), -1)
    u[ok] = np.round(uv[ok, 0]).astype(int)
    v[ok] = np.round(uv[ok, 1]).astype(int)
    ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not ok.any():
        return np.zeros((0, 3)), np.zeros(0)
    idx = np.flatnonzero(ok)
    # nearest surface per image cell over ALL points (so a nearer thing outside the mask hides the mask's pixels too)
    cell = (v[idx] // bin_px) * (W // bin_px + 1) + u[idx] // bin_px
    zmin = np.full(cell.max() + 1, np.inf)
    np.minimum.at(zmin, cell, z[idx])
    front = z[idx] <= zmin[cell] + behind_m
    inm = mask[v[idx], u[idx]].astype(bool)
    sel = idx[front & inm]
    return P[sel], z[sel]


def _mask_coverage(mask, P: np.ndarray, cam, cell_px: int = 16) -> float:
    """Share of the mask's cell_px x cell_px image cells that hold at least one of the points P (projected)."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0.0
    cells = set(((ys // cell_px) * (W // cell_px + 1) + xs // cell_px).tolist())
    if not len(P):
        return 0.0
    uv = _project(cam, P)
    ok = np.isfinite(uv).all(1)
    u, v = uv[ok, 0].astype(int), uv[ok, 1].astype(int)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    got = set(((v[inb] // cell_px) * (W // cell_px + 1) + u[inb] // cell_px).tolist())
    return len(cells & got) / len(cells)


def _in_mask(P: np.ndarray, cam, mask) -> np.ndarray:
    m = np.asarray(mask, bool)
    uv = _project(cam, P)
    ok = np.isfinite(uv).all(1)
    u = np.where(ok, np.round(uv[:, 0]), -1).astype(int)
    v = np.where(ok, np.round(uv[:, 1]), -1).astype(int)
    ok &= (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
    out = np.zeros(len(P), bool)
    out[ok] = m[v[ok], u[ok]]
    return out


def _hull_coverage(mask, P: np.ndarray, cam) -> float:
    """Share of the mask inside the convex hull of the points P (projected): how much of it sparse points span."""
    import cv2

    area = float(np.asarray(mask, bool).sum())
    uv = _project(cam, P) if len(P) else np.zeros((0, 2))
    uv = uv[np.isfinite(uv).all(1)]
    if area <= 0 or len(uv) < 3:
        return 0.0
    hull = cv2.convexHull(uv.astype(np.float32))
    poly = np.zeros(np.asarray(mask).shape, np.uint8)
    cv2.fillConvexPoly(poly, np.round(hull).astype(np.int32), 1)
    return float((poly.astype(bool) & np.asarray(mask, bool)).sum()) / area


def _touches_edge(mask, margin_px: int = 3) -> bool:
    m = np.asarray(mask, bool)
    return bool(m[:margin_px].any() or m[-margin_px:].any() or m[:, :margin_px].any() or m[:, -margin_px:].any())
