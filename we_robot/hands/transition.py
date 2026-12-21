"""Collision-free finger path between two hand shapes (common layer).

    path = plan(lib, "right", now_deg, ("power", 1.0), "pinch_side", 60)
    path.waypoints      # [now, ..., target] joint angles (deg); straight lines between them are clear
    path.route          # e.g. "back along power -> open -> into pinch_side (spare fingers first)"
    path.clearance_m    # smallest finger-finger clearance along the whole path

Straight joint interpolation can bring fingers into contact. The planner checks the following routes in order
and takes the first with clearance along every segment.

1. direct;
2. staged: the fingers the new (or the current) posture works with first,
   then the rest, or the other way round;
3. out of the current posture along its own keyframes to its open end, then
   (direct or staged) to the new posture's open end, then along its keyframes
   to the value;
4. like 3, but through `open` in the middle.

The library's own keyframe paths are checked when the library is built, so
routes 3-4 rest on checked segments. Nothing else (objects, the table) is
considered here; that is the caller's pre-check. Offline geometry only.

A posture with a thumb stage (the hooks: past `thumb_stage.from` = 1.2 only the
thumb moves, down onto the outside of the hooked fingers) is never crossed in one
straight line to keep the thumb clear of the curling fingers. A change that ends past `from`
without starting there goes to the posture at `from` first (the fingers close
with the thumb waiting in front; any of the routes above), then along the
stage's keyframes (only the thumb moves). A change that starts past `from` and
ends anywhere else goes back along the stage to `from` first (the thumb lifts
off), then on (the fingers open).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from we_robot.hands.collision import checker
from we_robot.hands.library import PostureLibrary

FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
MIN_CLEARANCE_M = 0.0005


@dataclass
class Path:
    waypoints: list[np.ndarray]   # deg, first = start, last = target
    route: str
    clearance_m: float
    ok: bool


def _open_end(lib: PostureLibrary, side: str, name: str) -> float | None:
    p = lib.get(name, hidden_ok=True)
    if p.param is None:
        return None
    lo, hi = p.range(side)
    return lo if p.param == "closure" else hi   # closure 0 / widest aperture


def _along(lib, side, name, v0, v1) -> list[np.ndarray]:
    """Keyframes of posture `name` strictly between v0 and v1, then v1."""
    p = lib.get(name, hidden_ok=True)
    if p.param is None or v0 is None or v1 is None:
        return [lib.joints_deg(side, name, v1)]
    lo, hi = sorted((v0, v1))
    mids = sorted((k for k, _ in p.keys[side] if lo < k < hi), reverse=v1 < v0)
    return [lib.joints_deg(side, name, k) for k in mids] + [lib.joints_deg(side, name, v1)]


def _staged(a, b, groups) -> dict[str, list[np.ndarray]]:
    """Direct, then for each finger group: the group first / the rest first."""
    out = {"direct": [b]}
    for group in groups:
        if not group or len(group) == len(FINGERS):
            continue
        m = np.zeros(20, bool)
        for f in group:
            i = FINGERS.index(f) * 4
            m[i:i + 4] = True
        rest_first, group_first = a.copy(), a.copy()
        rest_first[~m] = b[~m]
        group_first[m] = b[m]
        names = "+".join(f.split("_")[0] for f in group)
        out[f"{names} last"] = [rest_first, b]
        out[f"{names} first"] = [group_first, b]
    return out


def _stage_from(lib: PostureLibrary, name: str) -> float | None:
    """The closure past which only the thumb moves (`thumb_stage.from`, the hooks), or None."""
    p = lib.get(name, hidden_ok=True)
    return p.thumb_stage_from() if p.param == "closure" else None


def _ignore(lib: PostureLibrary, side: str, states) -> list[tuple[str, str]] | None:
    """The finger pairs that may overlap at any of `states` [(posture, value)]: inside a posture's press segment its own
    pressing fingers (checked that way at build time); past a hook's thumb stage its thumb and the hooked fingers
    (the thumb comes onto them)."""
    ignore = []
    for n, v in states:
        pn = lib.get(n, hidden_ok=True)
        if pn.fingers_meet(side, v):
            # the posture's own pressing pairs (a tripod presses the thumb on two fingers)
            pairs = list(pn.press_pairs) or ([("thumb", "index_finger")] if pn.param == "aperture_mm"
                                             else [("thumb", "*")])
            ignore += [tuple(x) for x in pairs if tuple(x) not in ignore]
    return ignore or None


def _thumb_stage_leg(lib, side, col, now, name, v0, v1) -> tuple[list[np.ndarray], float, bool]:
    """Along posture `name`'s keyframes from v0 to v1 (a thumb stage: only the thumb moves), starting at joints `now`:
    (waypoints after `now`, clearance, clear enough). The stage's own pairs may overlap (as at build time)."""
    pts = _along(lib, side, name, v0, v1)
    ignore = _ignore(lib, side, ((name, v0), (name, v1)))
    floor = min(MIN_CLEARANCE_M, col.clearance(np.radians(now), ignore)[0] - 1e-4)
    c = min(col.path_clearance(np.radians(x), np.radians(y), ignore_fingers=ignore)[0]
            for x, y in zip([now] + pts[:-1], pts))
    return pts, c, c >= floor


def plan(lib: PostureLibrary, side: str, now_deg, current: tuple[str, float | None] | None,
         name: str, value: float | None, col=None) -> Path:
    col = col or checker(side)
    now = np.asarray(now_deg, float)
    eps = 1e-6
    # A thumb stage is never crossed in one straight line (module doc). Leaving one (from past `from` to anywhere but
    # the same stage): the thumb back along the stage to `from` first, then the rest from there.
    cur_ts = _stage_from(lib, current[0]) if current is not None and current[1] is not None else None
    if cur_ts is not None and float(current[1]) > cur_ts + eps and \
            not (name == current[0] and value is not None and float(value) >= cur_ts - eps):
        back, c, ok = _thumb_stage_leg(lib, side, col, now, current[0], float(current[1]), cur_ts)
        rest = plan(lib, side, back[-1], (current[0], cur_ts), name, value, col)
        return Path([now] + back + rest.waypoints[1:],
                    f"thumb back along {current[0]}'s thumb stage to {cur_ts:g} -> {rest.route}",
                    min(c, rest.clearance_m), ok and rest.ok)
    # Entering one (to past `from`, not already at or past it in the same posture): to the posture at `from` first
    # (the fingers close, the thumb waiting), then along the stage (only the thumb moves).
    new_ts = _stage_from(lib, name)
    if new_ts is not None and value is not None and float(value) > new_ts + eps and \
            not (current is not None and current[0] == name and current[1] is not None
                 and float(current[1]) >= new_ts - eps):
        first = plan(lib, side, now, current, name, new_ts, col)
        stage, c, ok = _thumb_stage_leg(lib, side, col, first.waypoints[-1], name, new_ts, float(value))
        return Path(first.waypoints + stage, f"{first.route} -> then the thumb stage along {name} to {float(value):g}",
                    min(c, first.clearance_m), ok and first.ok)
    target = lib.joints_deg(side, name, value)
    # the caller checks a model's posture name (a hidden posture, pinch_pad, still runs for the gripper condition)
    groups = [lib.get(name, hidden_ok=True).fingers] + ([lib.get(current[0], hidden_ok=True).fingers]
                                                        if current is not None else [])
    ignore = _ignore(lib, side, ((name, value),) + (((current[0], current[1]),) if current is not None else ()))
    base = col.clearance(np.radians(now), ignore)[0]
    floor = min(MIN_CLEARANCE_M, base - 1e-4)   # never worse than where we start

    def clear(points) -> float:
        return min((col.path_clearance(np.radians(x), np.radians(y), ignore_fingers=ignore)[0]
                    for x, y in zip(points[:-1], points[1:])),
                   default=np.inf)

    def link(a, b, label):
        """Best (direct or staged) segment list from a to b, or None."""
        for how, pts in _staged(a, b, groups).items():
            c = clear([a] + pts)
            if c >= floor:
                return pts, f"{label}{'' if how == 'direct' else f' ({how})'}", c
        return None

    tried = []
    first = link(now, target, f"straight to {name}")
    if first:
        return Path([now] + first[0], first[1], first[2], True)
    tried.append("direct/staged")
    # Out along the current posture, then into the new one along its keyframes.
    out_pts, out_label = [], ""
    if current is not None and lib.get(current[0], hidden_ok=True).param is not None and current[1] is not None:
        end = _open_end(lib, side, current[0])
        out_pts = _along(lib, side, current[0], current[1], end)
        out_label = f"back along {current[0]} -> "
    start = out_pts[-1] if out_pts else now
    entry_v = _open_end(lib, side, name)
    entry = lib.joints_deg(side, name, entry_v)
    into = _along(lib, side, name, entry_v, value) if entry_v is not None else []
    for via in (None, "open"):
        mids = [] if via is None else [lib.joints_deg(side, "open")]
        pts, labels, ok = list(out_pts), [out_label.rstrip(" ->")] if out_label else [], True
        hops = [start] + mids + [entry]
        for a, b in zip(hops[:-1], hops[1:]):
            seg = link(a, b, "open" if b is not entry else f"into {name}")
            if seg is None:
                ok = False
                break
            pts += seg[0]
            labels.append(seg[1])
        if not ok:
            tried.append("via open" if via else "along keyframes")
            continue
        pts += into
        c = clear([now] + pts)
        if c >= floor:
            return Path([now] + pts, " -> ".join(x for x in labels if x), c, True)
        tried.append("via open" if via else "along keyframes")
    c = clear([now, target])
    return Path([now, target], "no clear route (" + ", ".join(tried) + " all touch)", c, False)
