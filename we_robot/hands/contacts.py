"""Where a posture's fingers touch an object, its reference point, its grasp axis and its opening — one rule for
every contact posture.

    c = posture_contacts(hand, q_rad, spec)          # spec = the posture's "contacts" entry in the library
    c["points"]["thumb"]        # contact point on the thumb, ON its phalanx axis (hand frame, m)
    c["surface"]["thumb"]       # the same contact on the finger's skin (CAD surface)
    c["mid"]                    # reference: midpoint of the thumb's point and the opposing points' centroid
    c["axis"]                   # grasp axis: unit, from the thumb's point toward the opposing points' centroid
    c["opening_mm"]             # signed: free space between the contact surfaces along the grasp axis

A spec names, per finger, how its contact point is found:

- ``{"at": "pad"}``: the finger's pad point (fingertip_ik.pad_local: the pad side of the last link, 6-14 mm
  back from the tip).
- ``{"at": "pad", "from_tip_mm": s}``: the pad of the last phalanx ``s`` mm back from the fingertip,
  measured along the phalanx axis (e.g. 6: near the tip but not the very tip, where the pad curves up toward the
  nail). Its face normal is the CAD surface normal there (contact_axes), not the phalanx's pad direction: near the tip
  the pad slopes 15-35 deg toward the tip.
- ``{"at": "segment", "link": <link suffix>}``: the centre of that phalanx on its axis (e.g. "index_finger_distal",
  the index finger's first segment from the tip); its skin point faces the other side. The option ``"from_tip_mm": s``
  (distal phalanges only) selects a point on the axis ``s`` mm back from the fingertip. With
  ``"level_phalanx": true``
  contact_axes' ``contact_finger_direction`` is perpendicular to this phalanx and to the contact face normal (pointing it
  down lays the phalanx level) instead of the lowest-parts-level direction.
- ``{"at": "ray", "from": <finger>, "links": [<link suffix>, ...]}``: where the line along the other
  finger's pad normal (the way that pad pushes) meets these links of this finger (e.g. pinch_side: the thumb pad
  pushes onto the side of the index finger's distal or middle phalanx). When the line misses, the surface
  point nearest to it stands in (`hit` False).

The thumb is always one side; every other finger in the spec is the opposing side. Each contact point is
moved from the skin to the phalanx axis at the same position along the finger. The opening is the distance
between the thumb's axis point and the opposing centroid minus the two sides' finger half-thicknesses there (axis to skin): the
width of an object that fits between the contact surfaces. It is negative when the surfaces overlap in the
hand model (pressing): then its sign comes from `axis_hint` (the posture's nominal axis), so it keeps
decreasing through contact.
"""

from __future__ import annotations

import numpy as np

from we_robot.hands import fingertip_ik as fi
from we_robot.hands.surface import _link_surface, pad_normal
from we_robot.hands.fingertip_ik import link_in_hand
from we_robot.kinematics import Hand


_AXIS: dict = {}


def _phalanx_axis_point(hand: Hand, link: str, q, x) -> np.ndarray:
    """The point on a phalanx's long axis (principal axis of its CAD surface, through its centroid) nearest x
    The axis is cached per link."""
    key = (hand.side, link)
    if key not in _AXIS:
        pts, _ = _link_surface(hand, link)
        c = pts.mean(axis=0)
        _AXIS[key] = (c, np.linalg.svd(pts - c, full_matrices=False)[2][0])
    c, u = _AXIS[key]
    T = link_in_hand(hand, link, q)
    cw, uw = T[:3, :3] @ c + T[:3, 3], T[:3, :3] @ u
    return cw + ((np.asarray(x) - cw) @ uw) * uw


def _pad(hand: Hand, q, finger: str) -> np.ndarray:
    t = link_in_hand(hand, fi._tip_link(hand, finger), q)
    return t[:3, :3] @ fi.pad_local(hand, finger) + t[:3, 3]


def _ray_hit(hand: Hand, q, src: str, links: list[str], ray_mm: float = 2.0):
    """(surface point, link, hit) where the line along `src`'s pad normal meets `links`."""
    pre = "r" if hand.side == "right" else "l"
    p, n = _pad(hand, q, src), pad_normal(hand, q, src)
    W, owner = [], []
    for i, link in enumerate(links):
        pts, _ = _link_surface(hand, f"{pre}_{link}")
        T = link_in_hand(hand, f"{pre}_{link}", q)
        W.append(pts @ T[:3, :3].T + T[:3, 3])
        owner.append(np.full(len(pts), i))
    W, owner = np.vstack(W), np.concatenate(owner)
    rel = W - p
    along = rel @ n
    perp = np.linalg.norm(rel - np.outer(along, n), axis=1)
    ok = along > -0.002
    near = ok & (perp < ray_mm / 1000)
    if near.any():
        cand = np.flatnonzero(near)
        k = int(cand[np.argmin(along[cand])])
        return W[k], f"{pre}_{links[int(owner[k])]}", True
    k = int(np.argmin(np.where(ok, perp, np.inf)))
    return W[k], f"{pre}_{links[int(owner[k])]}", False


def _segment_centre(hand: Hand, link: str, q) -> tuple[np.ndarray, np.ndarray]:
    """(centre on the phalanx's axis, unit axis direction) of a phalanx (its CAD surface's centroid and principal
    axis, hand frame)."""
    key = (hand.side, link)
    if key not in _AXIS:
        pts, _ = _link_surface(hand, link)
        c = pts.mean(axis=0)
        _AXIS[key] = (c, np.linalg.svd(pts - c, full_matrices=False)[2][0])
    c, u = _AXIS[key]
    T = link_in_hand(hand, link, q)
    return T[:3, :3] @ c + T[:3, 3], T[:3, :3] @ u


def _surface_toward(hand: Hand, link: str, q, centre: np.ndarray, axis: np.ndarray, toward: np.ndarray,
                    band_m: float = 0.004, cone_deg: float = 25.0) -> np.ndarray:
    """The phalanx's skin point from its axis centre toward `toward` (perpendicular to the phalanx axis): the
    median distance of the surface points within `band_m` of the centre along the axis and `cone_deg` of that
    direction."""
    pts, _ = _link_surface(hand, link)
    T = link_in_hand(hand, link, q)
    W = pts @ T[:3, :3].T + T[:3, 3]
    d = np.asarray(toward, float) - centre
    d = d - (d @ axis) * axis
    if np.linalg.norm(d) < 1e-9:
        return centre.copy()
    d /= np.linalg.norm(d)
    rel = W - centre
    along = rel @ axis
    perp = rel - np.outer(along, axis)
    r = np.linalg.norm(perp, axis=1)
    ok = (np.abs(along) < band_m) & (r > 1e-6)
    cosang = (perp[ok] @ d) / r[ok]
    sel = r[ok][cosang > np.cos(np.radians(cone_deg))]
    return centre + d * (float(np.median(sel)) if len(sel) else float(np.median(r[ok])))


def _axis_from_tip(hand: Hand, q, finger: str, from_tip_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """(the point on the distal phalanx's axis `from_tip_mm` back from the fingertip, the axis direction toward the tip)."""
    pre = "r" if hand.side == "right" else "l"
    c, u = _segment_centre(hand, f"{pre}_{finger}_distal", q)
    tip = link_in_hand(hand, fi._tip_link(hand, finger), q)[:3, 3]
    if float((tip - c) @ u) < 0:
        u = -u                                           # from the phalanx centre toward the tip
    return c + (float((tip - c) @ u) - from_tip_mm / 1000) * u, u


def _tip_pad(hand: Hand, q, finger: str, from_tip_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """(point on the distal phalanx's axis `from_tip_mm` back from the fingertip, the pad-side skin point there)."""
    pre = "r" if hand.side == "right" else "l"
    link = f"{pre}_{finger}_distal"
    a, u = _axis_from_tip(hand, q, finger, from_tip_mm)
    s = _surface_toward(hand, link, q, a, u, a + pad_normal(hand, q, finger), band_m=0.0012, cone_deg=12.0)
    return a, s


def finger_contact(hand: Hand, q, finger: str, entry: dict) -> tuple[np.ndarray, np.ndarray, bool]:
    """(point on the phalanx axis, point on the skin, hit) of one finger's pad or ray contact (a `segment` contact
    needs the other side's points: posture_contacts)."""
    pre = "r" if hand.side == "right" else "l"
    if entry.get("at", "pad") == "pad" and entry.get("from_tip_mm") is not None:
        a, s = _tip_pad(hand, q, finger, float(entry["from_tip_mm"]))
        return a, s, True
    if entry.get("at", "pad") == "pad":
        s, link, hit = _pad(hand, q, finger), f"{pre}_{finger}_distal", True
    else:
        s, link, hit = _ray_hit(hand, q, entry["from"], list(entry["links"]))
    return _phalanx_axis_point(hand, link, q, s), s, hit


def posture_contacts(hand: Hand, q, spec: dict, axis_hint=None) -> dict:
    """A ``{"at": "segment", "link": <link suffix>}`` contact is the centre of that phalanx on its
    axis; its skin point is the phalanx surface from there toward the other side (the thumb's point for an
    opposing finger, the opposing points' centre for the thumb)."""
    q = np.asarray(q, float)
    pre = "r" if hand.side == "right" else "l"
    pts, surf, hits, seg = {}, {}, {}, {}
    for f, entry in spec.items():
        if entry.get("at") == "segment":
            link = f"{pre}_{entry['link']}"
            pts[f], seg[f] = _segment_centre(hand, link, q)
            if entry.get("from_tip_mm") is not None:          # s mm back from the fingertip, on the axis
                pts[f] = _axis_from_tip(hand, q, f, float(entry["from_tip_mm"]))[0]
            seg[f] = (link, seg[f])
            hits[f] = True
            continue
        a, s, h = finger_contact(hand, q, f, entry)
        pts[f], surf[f], hits[f] = a, s, h
    for f, (link, ax) in seg.items():
        other = (np.mean([pts[g] for g in spec if g != "thumb"], axis=0) if f == "thumb" else pts["thumb"])
        band = 0.0015 if spec[f].get("from_tip_mm") is not None else 0.004
        surf[f] = _surface_toward(hand, link, q, pts[f], ax, other, band_m=band)
    opp = [f for f in spec if f != "thumb"]
    A = pts["thumb"]
    B = np.mean([pts[f] for f in opp], axis=0)
    rA = float(np.linalg.norm(surf["thumb"] - A))
    rB = float(np.mean([np.linalg.norm(surf[f] - pts[f]) for f in opp]))
    d = B - A
    dist = float(np.linalg.norm(d))
    hint = None if axis_hint is None else np.asarray(axis_hint, float) / np.linalg.norm(axis_hint)
    sign = 1.0 if hint is None or float(d @ hint) >= 0 else -1.0
    axis = d / dist if dist > 1e-9 else (hint if hint is not None else np.array([1.0, 0, 0]))
    if hint is not None and float(axis @ hint) < 0:
        axis = -axis
    return {"points": pts, "surface": surf, "hit": hits, "mid": (A + B) / 2, "axis": axis,
            "opposing_centroid": B, "radius_mm": {"thumb": rA * 1000, "opposing": rB * 1000},
            "opening_mm": (sign * dist - rA - rB) * 1000}
