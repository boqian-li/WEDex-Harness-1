"""Load frozen hand shapes and interpolate the 20 joint angles at a requested opening.

Use PostureLibrary.load().names() for public shapes. For each shape, get(name).range(side)
returns the supported parameter interval, or None for a static shape. Values outside
the interval raise PostureError. Distances in posture parameters use millimetres.
The kinematic references are expressed in the hand frame in metres.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).resolve().parent / "wuji2_postures.json"


class PostureError(ValueError):
    """An unknown posture, or a parameter outside its verified range."""


@dataclass(frozen=True)
class Posture:
    name: str
    description: str
    param: str | None          # "aperture_mm" | "diameter_mm" | "closure" | None (fixed)
    fingers: tuple[str, ...]
    keys: dict[str, list[tuple[float, np.ndarray]]]  # side -> [(param, joints_deg)]
    verified: str
    reference_kind: str = ""
    reference: dict[str, np.ndarray] | None = None     # side -> xyz, hand frame, m
    axes: dict[str, dict[str, np.ndarray]] | None = None  # side -> {name: unit vector}, hand frame
    reference_note: str = ""
    extra_references: dict[str, dict] | None = None   # name -> {"note": str, side: xyz (m)}

    def reference_names(self) -> list[str]:
        return [self.reference_kind] + list(self.extra_references or {})

    def extra_reference_m(self, side: str, name: str) -> np.ndarray:
        if not self.extra_references or name not in self.extra_references:
            have = ", ".join(self.extra_references or {}) or "none"
            raise PostureError(f"posture `{self.name}` has no `{name}` reference (extra references: {have})")
        return np.asarray(self.extra_references[name][side], float)

    reference_by_param: dict[str, list[tuple[float, np.ndarray]]] | None = None  # side -> [(param, xyz)]
    press_from: dict[str, float] | None = None      # below this parameter value the fingers press on each other
    #: how each contact finger's contact point is found (contacts.py); for every
    #: `aperture_mm` posture the parameter IS the contact opening (free space between the contact surfaces
    #: along the grasp axis on the hand model; < 0 = the surfaces press into each other)
    contacts: dict | None = None
    press_pairs: tuple[tuple[str, str], ...] = ()   # finger pairs that may overlap in the press segment
    preshape_mm: float | None = None                # diameter postures: set_hand_shape opens this much wider
    tip_gaps: dict[str, list[tuple[float, float]]] | None = None  # side -> [(param, thumb-index tip gap mm)]
    #: side -> [(param, {"contact_finger_direction": [3], "contact_face_normal": [3], "face_deg": {...},
    #: "beyond_mm": float})] (disk: contact_finger_direction and tips_beyond_plane_mm)
    contact_axes_by_param: dict[str, list[tuple[float, dict]]] | None = None
    #: Hooks: {"from": closure, "note": str, side: [per-keyframe facts]}: past `from` the fingers
    #: hold their closed joints and only the thumb moves, onto the outside of the hooked fingers (its own pairs with
    #: them, `press_pairs`, touch there by design)
    thumb_stage: dict | None = None

    def thumb_stage_from(self) -> float | None:
        """The closure past which only the thumb moves (hooks), or None."""
        return None if not self.thumb_stage or self.thumb_stage.get("from") is None else float(self.thumb_stage["from"])

    def fingers_meet(self, side: str, value: float | None) -> bool:
        """Whether the posture's own finger pairs (`press_pairs`) may touch at this value by design: below `press_from`
        (the press segment of a contact or wrap posture) or past `thumb_stage.from` (a hook's thumb stage)."""
        if value is None:
            return False
        pf = (self.press_from or {}).get(side)
        ts = self.thumb_stage_from()
        return (pf is not None and float(value) < pf) or (ts is not None and float(value) > ts + 1e-9)

    #: the unit vectors in a contact_axes entry
    CONTACT_VECTORS = ("contact_finger_direction", "contact_face_normal")

    def contact_axes(self, side: str, value: float | None = None) -> dict | None:
        """The posture's contact axes at this parameter value, hand frame, or None when the posture has
        none: {"contact_finger_direction": unit (3,), "contact_face_normal": unit (3,) (contact postures),
        "face_deg": {finger: deg}, "beyond_mm": float, "tips_beyond_plane_mm": {finger: mm} (disk)}. Linear between
        keyframes (vectors renormalised); `value` None or outside the range: the nearest end (the middle keyframe
        for None)."""
        rows = (self.contact_axes_by_param or {}).get(side)
        if not rows:
            return None
        ps = [p for p, _ in rows]
        if value is None:
            return self._axes_row(rows[len(rows) // 2][1])
        v = min(max(float(value), ps[0]), ps[-1])
        i = int(np.searchsorted(ps, v))
        if i <= 0:
            return self._axes_row(rows[0][1])
        if i >= len(rows):
            return self._axes_row(rows[-1][1])
        (p0, a), (p1, b) = rows[i - 1], rows[i]
        u = 0.0 if p1 == p0 else (v - p0) / (p1 - p0)
        out = {}
        for k, x in a.items():
            y = b.get(k, x)
            if isinstance(x, dict):
                out[k] = {f: float(x[f] + (y.get(f, x[f]) - x[f]) * u) for f in x}
            elif isinstance(x, (list, tuple)):
                w = np.asarray(x, float) + (np.asarray(y, float) - np.asarray(x, float)) * u
                out[k] = w / np.linalg.norm(w) if k in self.CONTACT_VECTORS else w
            else:
                out[k] = float(x + (y - x) * u)
        return out

    def _axes_row(self, row: dict) -> dict:
        out = {}
        for k, x in row.items():
            if isinstance(x, (list, tuple)):
                v = np.asarray(x, float)
                out[k] = v / np.linalg.norm(v) if k in self.CONTACT_VECTORS else v
            else:
                out[k] = dict(x) if isinstance(x, dict) else float(x)
        return out

    def tip_gap_mm(self, side: str, value: float) -> float | None:
        """The thumb-index fingertip distance (FK) at this parameter value (gripper.v0's width)."""
        t = (self.tip_gaps or {}).get(side)
        if not t:
            return None
        ps = [p for p, _ in t]
        return float(np.interp(float(value), ps, [g for _, g in t]))

    def reference_m(self, side: str, value: float | None = None) -> np.ndarray:
        """The reference point; for postures whose reference depends on the
        parameter (power: the axis of a cylinder of `value` mm), at `value`."""
        if not self.reference or side not in self.reference:
            raise PostureError(f"posture `{self.name}` has no reference point")
        table = (self.reference_by_param or {}).get(side)
        if table and value is not None:
            ps = [p for p, _ in table]
            v = min(max(float(value), ps[0]), ps[-1])
            return np.array([np.interp(v, ps, [x[i] for _, x in table]) for i in range(3)])
        return self.reference[side].copy()

    def range(self, side: str) -> tuple[float, float] | None:
        k = self.keys.get(side) or []
        if not k or self.param is None:
            return None
        ps = [p for p, _ in k]
        return min(ps), max(ps)


class PostureLibrary:
    def __init__(self, doc: dict):
        self.doc = doc
        self.postures: dict[str, Posture] = {}
        #: Keep hidden postures available to the gripper interface.
        self.hidden = {n for n, e in doc["postures"].items() if e.get("hidden")}
        for name, e in doc["postures"].items():
            keys = {}
            for side in ("left", "right"):
                ks = sorted(((float(k["param"]), np.asarray(k["joints_deg"], float)) for k in e.get(side) or []),
                            key=lambda x: x[0])
                keys[side] = ks
            ref = e.get("reference") or {}
            self.postures[name] = Posture(
                name, e["description"], e.get("param"), tuple(e.get("fingers") or ()), keys, e.get("verified", ""),
                reference_kind=ref.get("kind", ""),
                reference={s: np.asarray(ref[s], float) for s in ("left", "right") if s in ref} or None,
                axes={s: {k: np.asarray(v, float) for k, v in (e.get("axes") or {}).get(s, {}).items()}
                      for s in ("left", "right")} if e.get("axes") else None,
                reference_note=ref.get("note", ""),
                extra_references=e.get("extra_references"),
                press_from={s: e[f"{s}_press_from"] for s in ("left", "right") if f"{s}_press_from" in e} or None,
                contacts=e.get("contacts"),
                press_pairs=tuple(tuple(x) for x in e.get("press_pairs") or ()),
                preshape_mm=e.get("preshape_mm"),
                tip_gaps={s: sorted((float(k["param"]), float(k["tip_gap_mm"])) for k in e.get(s) or [] if "tip_gap_mm" in k)
                          for s in ("left", "right")} if any("tip_gap_mm" in k for k in e.get("right") or []) else None,
                contact_axes_by_param={s: sorted(((float(p), r) for p, r in rows), key=lambda x: x[0])
                                       for s, rows in e["contact_axes"].items()} if e.get("contact_axes") else None,
                thumb_stage=e.get("thumb_stage"),
                reference_by_param={s: sorted((float(p), np.asarray(x, float)) for p, x in rows)
                                    for s, rows in ref["by_param"].items()} if ref.get("by_param") else None)

    @classmethod
    def load(cls, path: Path = LIBRARY) -> PostureLibrary:
        return cls(json.loads(Path(path).read_text()))

    def names(self, available_only: bool = True, include_hidden: bool = False) -> list[str]:
        """List available postures, excluding hidden ones unless include_hidden is set."""
        return [n for n, p in self.postures.items() if (not available_only or p.keys["right"])
                and (include_hidden or n not in self.hidden)]

    def get(self, name: str, hidden_ok: bool = False) -> Posture:
        if name not in self.postures or (name in self.hidden and not hidden_ok):
            raise PostureError(f"unknown posture `{name}`; available: {', '.join(self.names())}")
        p = self.postures[name]
        if not p.keys["right"]:
            raise PostureError(f"posture `{name}` is not available: {p.verified}")
        return p

    def joints_deg(self, side: str, name: str, value: float | None = None) -> np.ndarray:
        p = self.get(name, hidden_ok=True)    # callers taking a model's posture name check it with get() first
        keys = p.keys[side]
        if p.param is None:
            return keys[0][1].copy()
        if value is None:
            raise PostureError(f"posture `{name}` needs {p.param}")
        lo, hi = p.range(side)
        v = float(value)
        if not lo - 1e-6 <= v <= hi + 1e-6:
            raise PostureError(f"{name} {p.param}={v:g} is outside its checked range {lo:g}..{hi:g}")
        ps = [k[0] for k in keys]
        i = int(np.searchsorted(ps, v))
        if i <= 0:
            return keys[0][1].copy()
        if i >= len(keys):
            return keys[-1][1].copy()
        (p0, q0), (p1, q1) = keys[i - 1], keys[i]
        u = 0.0 if p1 == p0 else (v - p0) / (p1 - p0)
        return q0 + (q1 - q0) * u

    def infer(self, side: str, joints_deg, tol_deg: float = 8.0) -> tuple[str, float | None] | None:
        """The library posture (and parameter) closest to these joints, when
        every joint is within `tol_deg` of it; else None."""
        c = self.infer_candidates(side, joints_deg, tol_deg)
        return None if not c else (c[0][1], c[0][2])

    def infer_candidates(self, side: str, joints_deg, tol_deg: float = 8.0) -> list[tuple[float, str, float | None]]:
        """Every library posture within `tol_deg` on every joint: [(largest joint difference, name, value)],
        closest first, one entry per posture (some postures share shapes at the ends of their
        ranges, e.g. power and sphere opened wide)."""
        q = np.asarray(joints_deg, float)
        found = []
        for n in self.names():
            best = None
            p = self.postures[n]
            keys = p.keys[side]
            cands = [(keys[0][0] if p.param else None, keys[0][1])]
            for (p0, q0), (p1, q1) in zip(keys[:-1], keys[1:]):
                for u in np.linspace(0, 1, 11)[1:]:
                    cands.append((p0 + (p1 - p0) * u, q0 + (q1 - q0) * u))
            for v, qk in cands:
                err = float(np.abs(qk - q).max())
                if err <= tol_deg and (best is None or err < best[0]):
                    best = (err, n, None if v is None else round(float(v), 2))
            if best is not None:
                found.append(best)
        return sorted(found, key=lambda x: x[0])

    def describe(self) -> list[dict]:
        out = []
        for n in self.names():
            p = self.postures[n]
            r = p.range("right")
            out.append({"name": n, "description": p.description, "param": p.param,
                        "range": list(r) if r else None, "verified": p.verified,
                        "reference": p.reference_kind, "reference_note": p.reference_note,
                        "extra_references": {k: v["note"] for k, v in (p.extra_references or {}).items()},
                        "press_from": (p.press_from or {}).get("right"), "thumb_stage_from": p.thumb_stage_from(),
                        "contact_fingers": list(p.contacts or {}), "preshape_mm": p.preshape_mm,
                        "axes": list(((p.axes or {}).get("right") or {}).keys()),
                        "contact_axes": [k for k in (p.contact_axes("right") or {}) if k in Posture.CONTACT_VECTORS]})
        return out
