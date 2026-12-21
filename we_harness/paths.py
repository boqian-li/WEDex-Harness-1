"""Arm motions as joint paths: `move_palm` along a polyline (`via`,
`approach`), with the fingers changing shape on the way (`shape_on_the_way`), and `move_both` (both arms in one
motion, starting and arriving together). The model gives the geometry; the harness turns it into joint paths (IK
along straight segments of the reference point, rotations about it), runs the hard checks (the robot only) and
the clearance report (information), then executes the motion. The model chooses the route around obstacles.
"""

from __future__ import annotations


import dataclasses
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from we_harness import geometry as g
from we_harness.ablation import depth_off, target_words

MAX_PATH_WAYPOINTS = 200


def _r(x, n: int = 3) -> list[float]:
    return [round(float(v), n) for v in x]


def _rot(q_wxyz) -> Rotation:
    return Rotation.from_quat(np.r_[q_wxyz[1:], q_wxyz[0]])


def _sl(side: str) -> slice:
    return slice(0, 7) if side == "left" else slice(7, 14)


def _resample(start, rows, n: int) -> list[np.ndarray]:
    """`rows` (the waypoints after `start`) resampled to n waypoints, linear in the waypoint index."""
    pts = [np.asarray(start, float)] + [np.asarray(r, float) for r in rows]
    if len(rows) == n:
        return [np.asarray(r, float) for r in rows]
    src = np.linspace(0.0, 1.0, len(pts))
    out = []
    for k in range(1, n + 1):
        t = k / n
        i = min(int(np.searchsorted(src, t, side="right")) - 1, len(pts) - 2)
        f = (t - src[i]) / max(src[i + 1] - src[i], 1e-12)
        out.append(pts[i] + (pts[i + 1] - pts[i]) * min(max(f, 0.0), 1.0))
    return out


def split_near(lag_joint, near: list[str]) -> tuple[list[str], list[str]]:
    """(the near-limit entries that concern the joint that fell behind, the others). `lag_joint`: the step service's
    "right J2"; `near`: near_joint_limits entries ("J2 at ...", "the wrist pair at J6 ... / J7 ..."). Without a known
    joint every entry counts as concerning it (the old behaviour)."""
    if not lag_joint:
        return list(near), []
    j = str(lag_joint).split()[-1]
    mine = [x for x in near if x.startswith(f"{j} ") or (j in ("J6", "J7") and x.startswith("the wrist pair"))]
    return mine, [x for x in near if x not in mine]


def _canonical(spec: dict[str, Any]) -> dict[str, Any]:
    """move_both side specs use non-null forms ([] / axis none / distance 0 / posture none); one shape for both."""
    a = dict(spec)
    rd = a.get("rotate_deg")
    a["rotate_deg"] = None if rd is None or len(rd) == 0 else list(rd)
    o = a.get("orient")
    a["orient"] = None if not o or o.get("axis") in (None, "none") else o
    ap = a.get("approach")
    a["approach"] = None if not ap or float(ap.get("distance_m") or 0) <= 0 else ap
    sh = a.get("shape_on_the_way")
    a["shape_on_the_way"] = None if not sh or (sh.get("posture") or "none") in ("none", "") else sh
    a["via"] = list(a.get("via") or [])
    return a


def _no_clearance(executor) -> bool:
    """Omit references to clearance reports when the selected variant has no depth information."""
    return depth_off(getattr(executor, "ablation", None))


class PathTools:
    """Mixed into Executor."""

    # ── pieces ───────────────────────────────────────────────────────────

    def _orient_rv(self, side, o, snap, post_override=None) -> tuple[np.ndarray | None, dict, str]:
        """(rotation vector rad, report, error) turning a hand axis onto a direction (and a second one as close as it
        can). With `post_override` (posture, value) the posture axis is the NEW posture's (shape_on_the_way)."""
        named = self.posture_axis_names(side, snap, post_override)      # the posture's own further axes (hook)
        # the posture's own axis by its own name (object_axis, bar_axis, ...) is posture_axis
        first = self.posture_first_axis_name(side, snap, post_override)
        if first:
            o = {**o, **{k: "posture_axis" for k in ("axis", "then_axis") if o.get(k) == first}}
        if o.get("axis") not in self.ORIENT_AXES and o.get("axis") not in named:
            return None, {}, f"orient.axis must be one of {list(self.ORIENT_AXES) + named}"
        to = np.asarray(o["to"], float)
        if np.linalg.norm(to) < 1e-6:
            return None, {}, "orient.to must be a direction (not zero)"

        def axis(name, pts=None, vec=None):
            if name == "hand_vector":
                # any fixed direction of the hand: components along the hand's axes now
                # (thumb side, palm normal, finger direction)
                vv = np.asarray(vec if vec is not None else [], float)
                if vv.shape != (3,) or np.linalg.norm(vv) < 1e-9:
                    return None, "bad vector"
                ax = g.hand_axes(snap, side)
                d = vv[0] * ax["thumb_side"] + vv[1] * ax["palm_normal"] + vv[2] * ax["finger_direction"]
                return d / np.linalg.norm(d), f"hand vector {[round(float(x), 3) for x in vv]} (thumb side, palm normal, finger direction)"
            if name == "points":
                # a hand axis from one hand point to another, for the fingers the hand will have
                pts = [p for p in (pts or []) if p]
                if len(pts) != 2 or any(p not in g.HAND_POINTS and p not in g.OTHER_HAND_POINTS for p in pts):
                    return None, "bad points"
                q = (self.library.joints_deg(side, *post_override) if post_override is not None
                     else snap.hand_deg[side])
                d = g.named_point_hand(side, pts[1], q) - g.named_point_hand(side, pts[0], q)
                if np.linalg.norm(d) < 1e-4:
                    return None, "bad points"
                _, rot = g.hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
                return rot @ (d / np.linalg.norm(d)), f"{pts[0]} to {pts[1]}"
            if (name != "posture_axis" and name not in named) or post_override is None:
                return self._axis_now(side, name, snap)
            axes = self.posture_axes_hand(side, post_override)
            if not axes:
                return None, ""
            key = name if name in axes else next(iter(axes))
            _, rot = g.hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
            return rot @ np.asarray(axes[key], float), key

        def tilt(v, label, deg, about):
            """The chosen axis turned `deg` about a direction fixed in the hand (`about`, along thumb side, palm normal,
            finger direction; right-handed)."""
            if v is None or deg is None or abs(float(deg)) < 1e-9:
                return v, label
            u = np.asarray(about if about is not None else [], float)
            if u.shape != (3,) or np.linalg.norm(u) < 1e-9:
                return None, "bad tilt"
            ax = g.hand_axes(snap, side)
            ub = u[0] * ax["thumb_side"] + u[1] * ax["palm_normal"] + u[2] * ax["finger_direction"]
            vt = Rotation.from_rotvec(ub / np.linalg.norm(ub) * np.radians(float(deg))).apply(v)
            return vt, f"{label} tilted {float(deg):g} deg about {[round(float(x), 3) for x in u]} (thumb side, palm normal, finger direction)"

        v, label = axis(o["axis"], o.get("axis_points"), o.get("axis_vector"))
        v, label = tilt(v, label, o.get("axis_tilt_deg"), o.get("axis_tilt_about"))
        if v is None and label == "bad tilt":
            return None, {}, ("axis_tilt_deg needs axis_tilt_about: [a, b, c] along thumb side, palm normal, finger "
                              "direction (not zero)")
        if v is None and label == "bad points":
            return None, {}, ("orient axis points needs axis_points: two different hand points "
                              f"({', '.join(g.HAND_POINTS)}, {', '.join(g.OTHER_HAND_POINTS)})")
        if v is None and label == "bad vector":
            return None, {}, ("orient axis hand_vector needs axis_vector: [a, b, c] along thumb side, palm normal, "
                              "finger direction (not zero)")
        if v is None:
            return None, {}, "the posture has no axis of its own; orient palm_normal, finger_direction, thumb_side or points"
        v, to = v / np.linalg.norm(v), to / np.linalg.norm(to)
        c = np.cross(v, to)
        ang = float(np.arctan2(np.linalg.norm(c), float(np.dot(v, to))))
        if np.linalg.norm(c) < 1e-9:
            c = np.cross(v, [1.0, 0, 0]) if abs(v[0]) < 0.9 else np.cross(v, [0, 1.0, 0])
        rv = c / np.linalg.norm(c) * ang
        rep = {"axis": label.replace("_", " "), "from": _r(v, 2), "to": _r(to, 2), "turn_deg": round(float(np.degrees(ang)), 1)}
        then_axis = o.get("then_axis") or "none"
        if then_axis != "none":
            if (then_axis not in self.ORIENT_AXES and then_axis not in named) or \
                    (then_axis == o["axis"] and then_axis not in ("points", "hand_vector")):
                return None, {}, f"orient.then_axis must be another of {list(self.ORIENT_AXES)} (or none)"
            to2 = np.asarray(o.get("then_to") or [], float)
            if to2.shape != (3,) or np.linalg.norm(to2) < 1e-6:
                return None, {}, "orient.then_to must be a direction [x, y, z] when then_axis is given"
            v2, label2 = axis(then_axis, o.get("then_axis_points"), o.get("then_axis_vector"))
            v2, label2 = tilt(v2, label2, o.get("then_axis_tilt_deg"), o.get("then_axis_tilt_about"))
            if v2 is None and label2 == "bad tilt":
                return None, {}, "then_axis_tilt_deg needs then_axis_tilt_about: [a, b, c] (not zero)"
            if v2 is None and label2 == "bad points":
                return None, {}, "orient then_axis points needs then_axis_points: two different hand points"
            if v2 is None and label2 == "bad vector":
                return None, {}, "orient then_axis hand_vector needs then_axis_vector: [a, b, c] (not zero)"
            if v2 is None:
                return None, {}, "the posture has no axis of its own; use another then_axis"
            R1 = Rotation.from_rotvec(rv)
            w = R1.apply(v2 / np.linalg.norm(v2))
            t2 = to2 / np.linalg.norm(to2)
            pw, pt = w - (w @ to) * to, t2 - (t2 @ to) * to
            if np.linalg.norm(pt) <= 1e-6:
                return None, {}, ("orient.then_to is parallel to orient.to: a turn about `to` cannot change where it "
                                  "points; give a then_to that is not along `to`")
            if np.linalg.norm(pw) <= 1e-6:
                return None, {}, (f"after the first turn the then_axis ({label2.replace('_', ' ')}) lies along `to`, so "
                                  "turning about `to` cannot aim it; choose a then_axis that is not along the first axis")
            if np.linalg.norm(pw) > 1e-6 and np.linalg.norm(pt) > 1e-6:
                phi = float(np.arctan2(np.cross(pw, pt) @ to, pw @ pt))
                R = Rotation.from_rotvec(to * phi) * R1
                rv = R.as_rotvec()
                left = float(np.degrees(np.arccos(np.clip(R.apply(v2 / np.linalg.norm(v2)) @ t2, -1, 1))))
                rep["then"] = {"axis": label2.replace("_", " "), "to": _r(t2, 2), "turn_deg": round(abs(np.degrees(phi)), 1),
                               "off_by_deg": round(left, 1)}
                rep["turn_deg"] = round(float(np.degrees(np.linalg.norm(rv))), 1)
        return rv, rep, ""

    def _shape_target(self, side, posture, value, snap) -> dict[str, Any]:
        """The finger target and collision-free route of a posture (as set_hand_shape), and its reference point."""
        from we_robot.hands.transition import plan as finger_route

        p = self.library.get(posture)
        size_note, diameter = None, None
        if p.param == "diameter_mm" and value is not None:
            lo, hi = p.range(side)
            if not lo - 1e-6 <= float(value) <= hi + 1e-6:
                raise ValueError(f"{posture} diameter {value:g} mm is outside {lo:g}..{hi:g} mm")
            diameter = float(value)
            value = min(hi, diameter + self._preshape_mm(posture))
            size_note = (f"fingers opened to the {value:g} mm shape; the reference point is the "
                         f"{p.reference_kind.replace('_', ' ')} of a {diameter:g} mm object; close with close_hand "
                         f"target {diameter:g}")
        if p.param is None:
            value = None
        q_new = np.asarray(self.library.joints_deg(side, posture, value), float)
        current, _ = self.posture_now(side, snap)
        route = finger_route(self.library, side, snap.hand_deg[side].copy(), current, posture, value, col=self._finger_checker(side))
        # Use the reference point for the requested closure.
        ref_h, label = self.posture_ref(side, posture, diameter if diameter is not None else value)
        return {"posture": posture, "value": value, "diameter": diameter, "q_new": q_new, "route": route,
                "ref_h": np.asarray(ref_h, float), "label": label, "size_note": size_note}

    @staticmethod
    def _route_at(route, u: float) -> np.ndarray:
        wps = [np.asarray(w, float) for w in route.waypoints]
        if len(wps) == 1:
            return wps[0]
        seg = np.array([float(np.abs(b - a).max()) for a, b in zip(wps[:-1], wps[1:])])
        tot = float(seg.sum()) or 1.0
        cum = np.r_[0.0, np.cumsum(seg)] / tot
        i = min(int(np.searchsorted(cum, u, side="right")) - 1, len(wps) - 2)
        f = (u - cum[i]) / max(cum[i + 1] - cum[i], 1e-12)
        return wps[i] + (wps[i + 1] - wps[i]) * min(max(f, 0.0), 1.0)

    # ── planning one arm ─────────────────────────────────────────────────

    def plan_palm(self, side: str, spec: dict[str, Any], snap) -> dict[str, Any]:
        """Try IK with joint-limit avoidance, then retry without it if necessary. For a reachable target with
        an infeasible straight path, try separate lift, turn, translate and lower stages."""
        plan = self._plan_palm_retry(side, spec, snap)
        pose = plan.pop("_pose", None)
        end_ok = plan.pop("_end_ok", None)
        if not getattr(self, "_in_flip", False):
            swing = plan.pop("_swing", False)
            if not plan.get("ok") and pose is not None and end_ok and not (spec or {}).get("via") \
                    and ("out of reach" in str(plan.get("detail", "")) or swing):
                # also when the only way found swings the arm: a staged way may not need to
                staged, tried = self._staged(side, spec, snap, pose)
                if staged is not None:
                    plan = staged
                else:
                    plan["detail"] = plan["detail"] + (f" (a staged way was tried as well: {tried}; "
                                                       f"{'none avoids the swing' if swing else 'out of reach too'})")
            self._note_posture(side, spec, snap, plan)
            self._note_turn(side, spec, snap, plan)
            if not plan.get("ok") and pose is not None and not end_ok and "out of reach" in str(plan.get("detail", "")):
                sh = (spec or {}).get("shape_on_the_way") or {}
                post = (sh["posture"], sh.get("value")) if sh.get("posture") not in (None, "none") else None
                near = self._nearest_reachable(side, snap, *pose[:5], post=post)
                if near:
                    plan["detail"] = plan["detail"] + ". " + near
                reach = self._reachable_palm_normals(side, snap, *pose[:5])
                if reach:
                    plan["reachable_palm_normals"] = reach
        return plan

    _AXIS_DIRS = (("down", (0.0, 0.0, -1.0)), ("up", (0.0, 0.0, 1.0)), ("forward", (1.0, 0.0, 0.0)),
                  ("back", (-1.0, 0.0, 0.0)), ("left", (0.0, 1.0, 0.0)), ("right", (0.0, -1.0, 0.0)))

    def _reachable_palm_normals(self, side, snap, target, appr, R_req, R0, off0) -> dict[str, Any] | None:
        """After an out-of-reach refusal: for each of the six base-axis directions, whether the
        arm holds the reference point at this target with the palm normal pointing that way (each by the smallest turn
        from the orientation asked for), and where the fingers then point. Six IK checks; facts only."""
        try:
            pn_now = np.asarray(g.hand_axes(snap, side)["palm_normal"], float)
            fd_now = np.asarray(g.hand_axes(snap, side)["finger_direction"], float)
            turn_req = R_req * R0.inv()
            pn_req = turn_req.apply(pn_now)
            rows = {}
            for name, d in self._AXIS_DIRS:
                d = np.asarray(d, float)
                c = float(np.clip(pn_req @ d, -1.0, 1.0))
                if c > 1.0 - 1e-9:
                    Rc = R_req
                elif c < -1.0 + 1e-9:            # opposite: half a turn about the finger direction asked for
                    Rc = Rotation.from_rotvec(np.pi * turn_req.apply(fd_now)) * R_req
                else:
                    ax = np.cross(pn_req, d)
                    Rc = Rotation.from_rotvec(ax / np.linalg.norm(ax) * np.arccos(c)) * R_req
                ok = self._pose_comfort(side, target, appr, Rc, R0, off0) is not None
                fd = (Rc * R0.inv()).apply(fd_now)
                rows[f"palm {name}"] = (f"reachable (fingers then point {_r(fd, 2)}, {g.direction_words(fd)})" if ok
                                        else "not reachable")
        except Exception:  # noqa: BLE001 - facts for the report only
            return None
        return {"at_target": _r(target), "palm_normal_asked": _r(pn_req, 2), **rows,
                "note": ("the six palm-normal directions along the base axes, each reached by the smallest turn from the "
                         "orientation asked for, checked for whether the arm can hold the reference point at this target "
                         "within its joint limits (the turn about the palm normal changes this too)")}

    def _staged(self, side, spec, snap, pose) -> tuple[dict | None, str]:
        """Check staged routes to a reachable endpoint. Turn at the raised start or above the target, then
        descend. Return the plan (if any) and the routes tried."""
        target, appr, R_end, R0, off0, g0 = pose
        rv_end = [float(x) for x in np.degrees((R_end * R0.inv()).as_rotvec())]
        top = max(float(g0[2]), float(target[2]) + (float(appr[2]) if appr is not None and appr[2] > 0 else 0.0))
        tried = []
        base = {k: v for k, v in (spec or {}).items() if k not in ("offset",)}
        base.update({"orient": None, "rotate_deg": rv_end, "rotate_frame": "base", "to": [float(x) for x in target],
                     "to_point": None, "by": None})
        self._no_global = True
        try:
            for lift in self.cfg.stage_lifts_m:
                z = top + float(lift)
                up = [float(g0[0]), float(g0[1]), z]
                over = [float(target[0]), float(target[1]), z]
                for turn_first in (True, False):
                    if turn_first:
                        via = [{"at": up, "rotate_deg": [0.0, 0.0, 0.0]}, {"at": up, "rotate_deg": rv_end},
                               {"at": over, "rotate_deg": rv_end}]
                        words = (f"up {100 * (z - g0[2]):.1f} cm to z {z:.3f}, turn there ({float(np.linalg.norm(rv_end)):.0f} "
                                 f"deg), move over the target at that height, then down to it")
                    else:
                        via = [{"at": up, "rotate_deg": [0.0, 0.0, 0.0]}, {"at": over, "rotate_deg": [0.0, 0.0, 0.0]},
                               {"at": over, "rotate_deg": rv_end}]
                        words = (f"up {100 * (z - g0[2]):.1f} cm to z {z:.3f}, move over the target, turn there "
                                 f"({float(np.linalg.norm(rv_end)):.0f} deg), then down to it")
                    tried.append(f"lift {100 * lift:.0f} cm ({'turn first' if turn_first else 'turn above the target'})")
                    plan = self._plan_palm_retry(side, {**base, "via": via}, snap)
                    for k_ in ("_pose", "_end_ok", "_swing"):
                        plan.pop(k_, None)
                    if plan.get("ok"):
                        plan.setdefault("extra", {})["path"] = (
                            f"staged: the straight way (turning while moving) was out of reach, the end pose is not; "
                            f"this motion goes {words}; checked like any path")
                        return plan, ", ".join(tried)
        finally:
            self._no_global = False
        return None, ", ".join(tried)

    def _pose_comfort(self, side, target, appr, R, R0, off0):
        """How far from its working posture (deg, the largest joint) the arm holds the reference point at `target` (and
        at the approach point) with the hand at R; None when it cannot within the joint limits."""
        q = self.backend.arm_now().copy()
        worst = 0.0
        for p in ([target] + ([target + appr] if appr is not None else [])):
            tcp = p + (R * R0.inv()).apply(off0)
            sol = self._end_pose(side, q, tcp, R)
            if sol is None:
                return None
            worst = max(worst, self._posture_cost(side, sol[_sl(side)]))
        return worst

    def _posture_cost(self, side, q7) -> float:
        """Score joint deviation from the working posture in degrees, adding twice the shortfall in clearance
        below 25 degrees from a joint limit."""
        dev = self._posture_dev(side, q7)
        cost = dev[0] if dev else 0.0
        lims = getattr(self.backend, "arm_joint_limits_deg", None)
        if lims is not None:
            lo, hi = (np.asarray(v, float) for v in lims(side))
            d = np.degrees(np.asarray(q7, float))
            room = float(np.min(np.minimum(d - lo, hi - d)))
            cost += 2.0 * max(0.0, 25.0 - room)
        return float(cost)

    def _end_pose(self, side, q, tcp_p, R, seeds=None):
        """14 joints holding the TCP at (tcp_p, R) within the joint limits and the wrist envelope (seeds: the arm
        now, the working posture), or None."""
        from we_robot.body import _fk, predict_arm

        b = self.backend
        sl = _sl(side)
        lo, hi = (np.radians(v) for v in b.arm_joint_limits_deg(side))
        wrist = b.wrist_envelope() if hasattr(b, "wrist_envelope") else None
        rest = np.radians(getattr(b, "REST_DEG", {}).get(side, np.degrees(q[sl])))
        for seed in (seeds if seeds is not None else [q[sl].copy(), rest]):
            qs_ = q.copy()
            qs_[sl] = np.clip(seed, lo, hi)
            for _ in range(40):
                p_n, r_n = _fk(b.kin, side, qs_)
                dp, rv = tcp_p - p_n, (R * r_n.inv()).as_rotvec()
                if np.linalg.norm(dp) < 1e-3 and np.linalg.norm(rv) < np.radians(1.0):
                    return qs_
                dp = dp * min(1.0, 0.03 / max(np.linalg.norm(dp), 1e-9))
                rv = rv * min(1.0, np.radians(15) / max(np.linalg.norm(rv), 1e-9))
                qs_ = predict_arm(b.kin, side, qs_, dp, np.degrees(rv), iters=10, limits=(lo, hi), null_gain=0.05,
                                  wrist=wrist, rest=b.ik_rest(side) if hasattr(b, "ik_rest") else None)
            p_n, r_n = _fk(b.kin, side, qs_)
            if np.linalg.norm(tcp_p - p_n) < 0.004 and np.degrees((R * r_n.inv()).magnitude()) < 2.0:
                return qs_
        return None

    def _nearest_reachable(self, side, snap, target, appr, R_req, R0, off0, post=None) -> str:
        """Describe a reachable orientation at the same point. Search 10–45 degree rotations around the base
        axes and prefer a comfortable arm posture among nearby solutions."""
        names = {"finger_direction": "finger direction", "palm_normal": "palm normal", "posture_axis": None}
        found = None
        for ang in (15, 30, 45):
            cands = []
            for axis_ in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]):
                Rc = Rotation.from_rotvec(np.radians(ang) * np.asarray(axis_, float)) * R_req
                ev = self._pose_comfort(side, target, appr, Rc, R0, off0)
                if ev is not None:
                    cands.append((ev, Rc))
            if cands:
                ev, Rc = min(cands, key=lambda c: c[0])
                found = (ang, ev, Rc)
                break
        if found is None:
            return "No hand orientation within 45 deg of the one asked for holds this position either"
        ang, ev, Rc = found
        words = []
        no_post = getattr(self, "ablation", None) == "no_postures"     # no posture axis named
        for nm in ("finger_direction", "palm_normal") + (() if no_post else ("posture_axis",)):
            if nm == "posture_axis" and post is not None:      # the posture the hand takes on the way
                axes = self.posture_axes_hand(side, post)
                if not axes:
                    continue
                label = next(iter(axes))
                _, rot = g.hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
                v = rot @ np.asarray(axes[label], float)
            else:
                v, label = self._axis_now(side, nm, snap)
            if v is None:
                continue
            w = (Rc * R0.inv()).apply(np.asarray(v, float) / np.linalg.norm(v))
            words.append(f"{(names[nm] or label.replace('_', ' '))} {_r(w, 2)}")
        return (f"The nearest hand orientation found that holds this position is {ang} deg from the one asked for: "
                f"{', '.join(words)} (the arm then {ev:.0f} deg off its working posture)")

    def _posture_dev(self, side, q7):
        """(largest |joint - working posture| in deg, joint number, its angle, its working value), or None."""
        rest = getattr(self.backend, "REST_DEG", {}).get(side)
        if rest is None:
            return None
        d = np.degrees(np.asarray(q7, float))
        dev = np.abs(d - np.asarray(rest, float))
        j = int(np.argmax(dev))
        return float(dev[j]), j + 1, float(d[j]), float(rest[j])

    def _note_posture(self, side, spec, snap, plan):
        """Report arm deviation from the working posture and whether reversing the posture axis improves it or
        makes the pose reachable."""
        o = (spec or {}).get("orient") or {}
        # Check both the posture axis and the library's contact axes.
        flippable = ("posture_axis", *self._contact_vector_names(),
                     *([self.posture_first_axis_name(side, snap)] if self.posture_first_axis_name(side, snap) else []))
        flip_key = "to" if o.get("axis") in flippable else ("then_to" if o.get("then_axis") in flippable else None)
        flip_axis = o.get("axis") if flip_key == "to" else o.get("then_axis")
        dev = self._posture_dev(side, plan["qs"][-1]) if plan.get("ok") and plan.get("qs") else None
        dev0 = self._posture_dev(side, self.backend.arm_now()[_sl(side)])
        if dev is not None and dev[0] > 60 and (dev0 is None or dev[0] > dev0[0] + 15):
            plan.setdefault("extra", {})["arm_posture_at_end"] = (
                f"the arm ends with J{dev[1]} at {dev[2]:.0f} deg, {dev[0]:.0f} deg from its working posture "
                f"({dev[3]:.0f}); a twisted arm has less room left for the next motions")
        if flip_key is None or not o.get(flip_key):
            return
        if not plan.get("ok") or dev is None or dev[0] <= 60:
            return                      # refusals: the nearest-reachable search below says more, faster
        flipped = dict(spec)
        flipped["orient"] = dict(o)
        flipped["orient"][flip_key] = [-float(x) for x in o[flip_key]]
        self._in_flip = True
        try:
            alt = self._plan_palm_retry(side, flipped, snap)
        finally:
            self._in_flip = False
        if not alt.get("ok") or not alt.get("qs"):
            return
        dev2 = self._posture_dev(side, alt["qs"][-1])
        if dev2 is None:
            return
        what = {"posture_axis": "for a pinch the thumb and the index finger swap sides",
                }.get(flip_axis, f"{str(flip_axis).replace('_', ' ')} pointing the other way")
        words = (f"with {str(flip_axis).replace('_', ' ')} reversed ({_r(flipped['orient'][flip_key], 2)}: {what}) the same "
                 f"position is reachable with the arm within {dev2[0]:.0f} deg of its working posture")
        if plan.get("ok"):
            if dev2[0] < dev[0] - 30:
                plan["extra"]["posture_axis_reversed"] = words
        else:
            plan["detail"] = plan.get("detail", "") + ". Note: " + words

    #: Flag large wrist turns and limited joint clearance. Turning the other way can reduce cable strain.
    WRIST_ROOM_DEG = 20.0       # a wrist joint ending closer than this to its limit is flagged
    WRIST_TURN_DEG = 120.0      # a wrist joint turning further than this on the way is flagged
    ORIENT_TURN_DEG = 30.0      # an orient that turns the hand at least this far gets the joint-turn report
    OTHER_WAY_DEG = 90.0        # a rotate_deg at least this long gets the other sense planned as well

    def _joint_turns(self, side, q0, qs) -> dict[str, Any]:
        """The arm's joints along a planned path from q0 (7 rad): [start, end, change] in deg per joint (wrist J5-J7, arm
        J1-J4), and the flags: a wrist joint ending within WRIST_ROOM_DEG of its limit (J7 also of the |J7| the coupled
        wrist allows at the end J6), or turning more than WRIST_TURN_DEG on the way. Facts only."""
        b = self.backend
        d0 = np.degrees(np.asarray(q0, float))
        path = np.degrees(np.asarray([np.asarray(x, float) for x in qs])) if len(qs) else d0[None, :]
        d1 = path[-1]
        most = np.abs(path - d0).max(axis=0)
        row = lambda j: [round(float(d0[j]), 1), round(float(d1[j]), 1), round(float(d1[j] - d0[j]), 1),   # noqa: E731
                         round(float(most[j]), 1)]
        out: dict[str, Any] = {"wrist_deg": {f"J{j + 1}": row(j) for j in (4, 5, 6)},
                               "arm_deg": {f"J{j + 1}": row(j) for j in (0, 1, 2, 3)},
                               "format": ("[start, end, change, largest change on the way] deg, the joints of the planned "
                                          "path (IK)")}
        flags = []
        lims = getattr(b, "arm_joint_limits_deg", None)
        if lims is not None:
            lo, hi = (np.asarray(v, float) for v in lims(side))
            out["wrist_limits_deg"] = {f"J{j + 1}": [round(float(lo[j])), round(float(hi[j]))] for j in (4, 5, 6)}
            for j in (4, 5, 6):
                room_lo, room_hi = float(d1[j] - lo[j]), float(hi[j] - d1[j])
                room, lim = (room_lo, lo[j]) if room_lo < room_hi else (room_hi, hi[j])
                if room < self.WRIST_ROOM_DEG:
                    flags.append(f"J{j + 1} ends at {d1[j]:.0f} deg, {max(room, 0.0):.0f} deg from its limit {lim:.0f}")
        w = b.wrist_envelope() if hasattr(b, "wrist_envelope") else None
        if w is not None:
            from we_robot.body import wrist_max_roll

            cap = float(np.degrees(wrist_max_roll(w[0], np.radians(d1[5])) - w[1]))
            room7 = cap - abs(float(d1[6]))
            if room7 < self.WRIST_ROOM_DEG and not any(f.startswith("J7 ") for f in flags):
                flags.append(f"J7 ends at {d1[6]:.0f} deg, {max(room7, 0.0):.0f} deg from the |J7| {cap:.0f} the coupled "
                             f"wrist allows at J6 {d1[5]:.0f}")
        for j in (4, 5, 6):
            if most[j] > self.WRIST_TURN_DEG:
                flags.append(f"J{j + 1} turns {most[j]:.0f} deg on the way ({d0[j]:.0f} -> {d1[j]:.0f})")
        out["flags"] = flags
        return out

    def _hand_turned(self, side, qs, u) -> float:
        """How far the hand turns about the base direction u (deg, signed, right-handed) along the joint path qs from
        the arm now: the sum of the turns between consecutive waypoints."""
        b = self.backend
        q = b.arm_now().copy()
        _, r_prev = b.tcp_of(side, q)
        total = 0.0
        for qk in qs:
            q[_sl(side)] = np.asarray(qk, float)
            _, rk = b.tcp_of(side, q)
            total += float((rk * r_prev.inv()).as_rotvec() @ np.asarray(u, float))
            r_prev = rk
        return float(np.degrees(total))

    def _note_turn(self, side, spec, snap, plan):
        """For a move_palm that turns the hand (rotate_deg, a via's rotate_deg, or an orient turning at least
        ORIENT_TURN_DEG): the wrist and arm joints start -> end on the planned path, with flags (`wrist_turn`); for a
        rotate_deg of at least OTHER_WAY_DEG, and for an orient whose turn is flagged, the same end orientation reached
        the other way round (the opposite sense), planned and checked the same way, with its joint turns, so the model
        can choose. Nothing is chosen here. A refusal of a long rotate_deg says whether the other way is reachable."""
        a = _canonical(spec or {})
        b = self.backend
        sl = _sl(side)
        rd = np.asarray(a["rotate_deg"], float) if a.get("rotate_deg") is not None else None
        via_turn = any(len(v.get("rotate_deg") or []) == 3 and np.linalg.norm(v["rotate_deg"]) >= 1.0 for v in a["via"])
        R0 = _rot(snap.tcp_q[side])
        if plan.get("ok") and plan.get("R_goal") is not None:
            short = (plan["R_goal"] * R0.inv()).as_rotvec()
        else:
            short = None
        if rd is not None and float(np.linalg.norm(rd)) >= 1.0:
            turn = float(np.linalg.norm(rd))
            want_alt = turn >= self.OTHER_WAY_DEG and not a["via"]
            alt_of = rd
        elif a.get("orient") is not None and short is not None and float(np.degrees(np.linalg.norm(short))) >= self.ORIENT_TURN_DEG:
            turn = float(np.degrees(np.linalg.norm(short)))
            want_alt, alt_of = None, np.degrees(short)          # None: decided by the flags below
        elif via_turn and plan.get("ok"):
            turn, want_alt, alt_of = float(np.degrees(np.linalg.norm(short))) if short is not None else 0.0, False, None
        else:
            return
        q0 = b.arm_now()[sl]
        u = None
        for v_ in (alt_of, None if short is None else np.degrees(short)):
            if v_ is not None and float(np.linalg.norm(v_)) > 1e-6:
                u = np.asarray(v_, float) / float(np.linalg.norm(v_))
                break
        rep: dict[str, Any] | None = None
        if plan.get("ok") and plan.get("qs"):
            rep = {"turn_deg": round(turn, 1), **self._joint_turns(side, q0, plan["qs"])}
            if u is not None:
                # which way the planned path actually turns the hand (a joint-space fallback can turn it either way)
                rep.update({"turn_axis": _r(u, 3), "hand_turned_deg": round(self._hand_turned(side, plan["qs"], u), 1)})
            if want_alt is None:
                want_alt = bool(rep["flags"]) and not a["via"]
        elif not (want_alt and "out of reach" in str(plan.get("detail", ""))):
            return
        other = None
        if want_alt and alt_of is not None:
            n_ = float(np.linalg.norm(alt_of))
            alt_vec = np.asarray(alt_of, float) * (n_ - 360.0) / n_
            spec2 = {**(spec or {}), "rotate_deg": [float(x) for x in alt_vec], "rotate_frame": "base", "orient": None}
            # straight ways only: the joint-space fallback reaches the same end pose but turns the hand whichever way
            self._in_flip, no_global = True, getattr(self, "_no_global", False)
            self._no_global = True
            try:
                alt = self._plan_palm_retry(side, spec2, snap)
            finally:
                self._in_flip, self._no_global = False, no_global
            for k_ in ("_pose", "_end_ok", "_swing"):
                alt.pop(k_, None)
            other = {"rotate_deg": _r(alt_vec, 1), "rotate_frame": "base", "turn_deg": round(abs(360.0 - n_), 1),
                     "same_end_orientation": True}
            turned = self._hand_turned(side, alt["qs"], u) if alt.get("ok") and alt.get("qs") and u is not None else None
            want = n_ - 360.0                        # about the axis of the turn asked: the opposite sense
            if turned is not None and abs(turned - want) <= 20.0:
                other.update({"reachable": True, "hand_turned_deg": round(turned, 1), **self._joint_turns(side, q0, alt["qs"])})
                other.pop("format", None)
                other.pop("wrist_limits_deg", None)
                for k_ in ("arm_posture_change", "arm_swing", "path"):
                    if alt.get("extra", {}).get(k_):
                        other[k_] = alt["extra"][k_]
            elif turned is not None:
                other.update({"reachable": False, "why": (
                    f"no straight way turns the hand the other way round from here: the planner reaches that end "
                    f"orientation only by a joint-space move that turns the hand {turned:.0f} deg about the turn's axis "
                    f"(the other way would be {want:.0f})")})
            else:
                why = str(alt.get("detail") or alt.get("error") or "")
                other.update({"reachable": False, "why": why[:240] + ("..." if len(why) > 240 else "")})
        if rep is not None:
            if other is not None:
                rep["other_way"] = other
            plan.setdefault("extra", {})["wrist_turn"] = rep
        elif other is not None and other.get("reachable"):
            plan["other_way"] = other
            w = other["wrist_deg"]
            plan["detail"] = plan.get("detail", "") + (
                f". The same end orientation the other way round (rotate_deg {other['rotate_deg']} base frame, "
                f"{other['turn_deg']:g} deg) is reachable: wrist " + ", ".join(f"{k} {v[0]:g} -> {v[1]:g}" for k, v in w.items())
                + (f" ({'; '.join(other['flags'])})" if other["flags"] else ""))

    @staticmethod
    def _contact_vector_names() -> tuple[str, ...]:
        """The library's contact axes (Posture.CONTACT_VECTORS), or none when the library has no such list."""
        try:
            from we_robot.hands.library import Posture

            return tuple(getattr(Posture, "CONTACT_VECTORS", ()))
        except Exception:  # noqa: BLE001
            return ()

    def _plan_palm_retry(self, side: str, spec: dict[str, Any], snap) -> dict[str, Any]:
        b = self.backend
        gain, rest = getattr(b, "ik_null_gain", 0.0), getattr(b, "ik_rest_gain", 0.0)
        plan = self._plan_palm(side, spec, snap)
        if (gain > 0 or rest > 0) and not plan.get("ok") and "out of reach" in str(plan.get("detail", "")):
            b.ik_null_gain, b.ik_rest_gain = 0.0, 0.0
            try:
                again = self._plan_palm(side, spec, snap)
            finally:
                b.ik_null_gain, b.ik_rest_gain = gain, rest
            if again.get("ok"):
                return again
        return plan

    def _plan_palm(self, side: str, spec: dict[str, Any], snap) -> dict[str, Any]:
        """A joint path for one arm: the reference point along straight segments through the `via` points (and the
        approach point) to the target, turning about it, the fingers along their route when the shape changes.
        Returns {"ok": True, ...} or a refusal/error report (nothing planned moves)."""
        a = _canonical(spec)
        ref, rerr = g.reference_spec(a)
        if rerr:
            return {"ok": False, "error": rerr}
        a["reference"] = ref
        b = self.backend
        shape = a.get("shape_on_the_way")
        tgt = None
        choice0, _ = g.split_offset(a.get("reference"))
        _, ref_at = g.split_at(choice0)
        at_now = None        # with reference_at: (hand-frame reference at the value now, that value, posture)
        if shape:
            tgt = self._shape_target(side, shape["posture"], shape.get("value"), snap)
            choice, off = g.split_offset(a.get("reference"))
            choice, _ = g.split_at(choice)
            if choice in (None, "posture") and ref_at is not None:
                post_t = (tgt["posture"], tgt["diameter"] if tgt.get("diameter") is not None else tgt["value"])
                try:
                    ref_h, ref_label = self.posture_reference_at(side, post_t, ref_at)
                except ValueError as e:
                    return {"ok": False, "error": str(e)}
                ref_label += " (with the new posture)"
                at_now = (tgt["ref_h"], post_t[1], tgt["posture"])
            elif choice in (None, "posture"):
                ref_h, ref_label = tgt["ref_h"], tgt["label"]
            elif choice in ("approach", "press"):
                ref_h = self.library.get(tgt["posture"]).extra_reference_m(side, choice)
                ref_label = f"{tgt['posture']} {'approach point' if choice == 'approach' else 'pressing point'}"
            elif choice == "tcp":
                ref_h, ref_label = self.reference_hand(side, "tcp", snap)
            else:
                ref_h, ref_label = (g.named_point_hand(side, choice, tgt["q_new"]),
                                    f"{g.reference_label(choice)} (with the new posture)")
            if off is not None:
                ref_h = ref_h + g.hand_axes_matrix(side) @ off
                ref_label += f" + offset {[round(float(x), 4) for x in off]} m (thumb side, palm normal, finger direction)"
        else:
            try:
                ref_h, ref_label = self.reference_hand(side, a.get("reference"), snap)
            except ValueError as e:
                if ref_at is None:
                    raise
                return {"ok": False, "error": str(e)}
            if ref_at is not None:
                post_n = self.posture_now(side, snap)[0]
                at_now = (self.reference_hand(side, "posture", snap)[0], self.reference_value_now(side, post_n), post_n[0])
        ref_off = g.split_offset(a.get("reference"))[1]
        if at_now is not None and ref_off is not None:     # the same offset on both, so the shift is the value's alone
            at_now = (at_now[0] + g.hand_axes_matrix(side) @ ref_off, *at_now[1:])
        g0 = g.to_base(snap, side, ref_h)
        extra: dict[str, Any] = {}
        if a.get("orient") is not None:
            if a.get("rotate_deg") is not None:
                return {"ok": False, "error": "give `orient` or `rotate_deg`, not both"}
            rv, orep, err = self._orient_rv(side, a["orient"], snap, (tgt["posture"], tgt["value"]) if tgt else None)
            if err:
                return {"ok": False, "error": err}
            extra["orient"] = orep
        else:
            rv = np.radians(np.asarray(a["rotate_deg"] if a.get("rotate_deg") is not None else [0, 0, 0], float))
        if all(a.get(k) is None for k in ("to", "to_point", "by")):
            if a["via"]:
                return {"ok": False, "error": f"with `via`, give the target too ({target_words(getattr(self, 'ablation', None))})"}
            if a.get("rotate_deg") is None and a.get("orient") is None and not shape:
                return {"ok": False, "error": f"give {target_words(getattr(self, 'ablation', None))} (or only a turn: rotate_deg / orient)"}
            a["by"] = [0.0, 0.0, 0.0]
        # a relative move builds on the previous move's target when that one arrived and nothing moved since, so the
        # arm's few-mm holding error does not add up over small moves (3-4 mm per step, 9 mm in all)
        g_by = g0
        if a.get("by") is not None and a.get("to") is None and a.get("to_point") is None:
            g_by, by_note = self._by_base(side, a, g0, ref_label)
            if by_note:
                extra["by_from"] = by_note
        target, err = self._palm_target(a, g_by)
        if err:
            return {"ok": False, "error": err}
        R0 = _rot(snap.tcp_q[side])
        R_end = Rotation.from_rotvec(rv) * R0
        off0 = snap.tcp_p[side] - g0
        appr = None
        if a.get("approach") is not None:
            d_ = np.asarray(a["approach"].get("from") or [0, 0, 1.0], float)
            if np.linalg.norm(d_) > 1e-6:
                appr = d_ / np.linalg.norm(d_) * float(np.clip(a["approach"].get("distance_m") or 0.05, 0.01, 0.15))
        o_ = a.get("orient") or {}
        if o_ and (o_.get("then_axis") or "none") == "none" and not getattr(self, "_in_flip", False):
            # only one axis given: the turn about it is free; take the one the arm reaches closest to its working
            # posture (92% of orients fixed both axes, often at the edge of the wrist's range)
            ax = np.asarray(o_["to"], float)
            ax = ax / np.linalg.norm(ax)
            cands = []
            for k in range(12):
                phi = np.radians(30.0 * k)
                Rc = Rotation.from_rotvec(ax * phi) * R_end
                ev = self._pose_comfort(side, target, appr, Rc, R0, off0)
                if ev is None:
                    continue
                cands.append(((ev, min(k, 12 - k)), Rc, 30 * k))
            cands.sort(key=lambda c: c[0])
            # the end pose's IK (seeded from the arm now and the working posture) is not the posture the straight way
            # ends in: for the best few, the straight way's own end joints decide
            best = None
            q_now = b.arm_now().copy()
            for key, Rc, deg in cands[:3]:
                end_t = target + (Rc * R0.inv()).apply(off0)
                tcp0 = snap.tcp_p[side]
                L = float(np.linalg.norm(end_t - tcp0))
                A = float(np.degrees((Rc * R0.inv()).magnitude()))
                n_ = max(1, int(np.ceil(max(L / self.cfg.step_m, A / self.cfg.step_deg))))
                sl_r = Slerp([0.0, 1.0], Rotation.concatenate([R0, Rc]))
                rots = [sl_r(i / n_) for i in range(n_ + 1)]
                tcps = [tcp0 + (end_t - tcp0) * i / n_ for i in range(n_ + 1)]
                seg = b.arm_path_to(side, [tcps[i] - tcps[i - 1] for i in range(1, n_ + 1)],
                                    [np.degrees((rots[i] * rots[i - 1].inv()).as_rotvec()) for i in range(1, n_ + 1)],
                                    q14=q_now, limit=10 ** 5)
                qe = q_now.copy()
                qe[_sl(side)] = seg[-1]
                pe, re = b.tcp_of(side, qe)
                there = float(np.linalg.norm(pe - end_t)) * 1000 <= self.cfg.arrive_tolerance_mm and \
                    float(np.degrees((Rc * re.inv()).magnitude())) <= 3.0
                cost = self._posture_cost(side, seg[-1]) if there else key[0] + 1000.0
                k2 = (cost, key[1])
                if best is None or k2 < best[0]:
                    best = (k2, Rc, deg)
            if best is not None and best[2] != 0:
                R_end = best[1]
                rv = (R_end * R0.inv()).as_rotvec()
                turn = best[2] if best[2] <= 180 else best[2] - 360
                extra.setdefault("orient", {})["free_turn"] = (
                    f"only one axis was given: the hand is turned {turn:+d} deg about it from the smallest turn, to "
                    f"where the arm stays closest to its working posture and away from its joint limits")
        poses: list[list] = []
        for k, v in enumerate(a["via"]):
            at = np.asarray(v.get("at") or [], float)
            by = np.asarray(v.get("by") or [], float)
            if (at.shape == (3,)) == (by.shape == (3,)):
                return {"ok": False, "error": f"via[{k}]: give `at` [x, y, z] (absolute) or `by` [dx, dy, dz] (from where "
                                              "the reference point starts), not both"}
            if by.shape == (3,):
                at = g_by + by
            vr = v.get("rotate_deg") or []
            if len(vr) not in (0, 3):
                return {"ok": False, "error": f"via[{k}].rotate_deg must be [] or [rx, ry, rz]"}
            poses.append([at, Rotation.from_rotvec(np.radians(np.asarray(vr, float))) * R0 if len(vr) == 3 else None, f"via {k + 1}"])
        if a.get("approach") is not None:
            d = np.asarray(a["approach"].get("from") or [0, 0, 1.0], float)
            if np.linalg.norm(d) < 1e-6:
                return {"ok": False, "error": "approach.from must be a direction (not zero)"}
            d = d / np.linalg.norm(d)
            dist = float(np.clip(a["approach"].get("distance_m") or 0.05, 0.01, 0.15))
            pre = target + d * dist
            poses.append([pre, R_end, "the approach point"])
            extra["approach_point"] = _r(pre)
        poses.append([target, R_end, "the target"])
        # orientations not given at a via: turn evenly with the distance travelled
        pts = [g0] + [p[0] for p in poses]
        cum = np.r_[0.0, np.cumsum([float(np.linalg.norm(b_ - a_)) for a_, b_ in zip(pts[:-1], pts[1:])])]
        known = [(0.0, R0)] + [(cum[k + 1], p[1]) for k, p in enumerate(poses) if p[1] is not None]
        for k, p in enumerate(poses):
            if p[1] is None:
                s_ = cum[k + 1]
                lo = max((c for c in known if c[0] <= s_), key=lambda c: c[0])
                hi = min((c for c in known if c[0] >= s_), key=lambda c: c[0])
                f = 0.0 if hi[0] - lo[0] < 1e-9 else (s_ - lo[0]) / (hi[0] - lo[0])
                p[1] = Slerp([0.0, 1.0], Rotation.concatenate([lo[1], hi[1]]))(f)
        off = snap.tcp_p[side] - g0
        tcp_of_pose = lambda p, R: p + (R * R0.inv()).apply(off)        # noqa: E731
        env = getattr(b, "envelope", None) or {}
        for p, R, what in poses:
            t = tcp_of_pose(p, R)
            if env.get("box_min") and env.get("box_max") and (np.any(t < np.asarray(env["box_min"]) - 1e-6)
                                                              or np.any(t > np.asarray(env["box_max"]) + 1e-6)):
                return {"ok": False, "hand": side, "stop": "refused", "steps": "0",
                        "detail": f"{what} puts the TCP at {_r(t)}, outside the workspace box "
                                  f"{env['box_min']}..{env['box_max']} m; nothing moved"}
        q = b.arm_now().copy()
        q_begin = q.copy()
        sl = _sl(side)
        # Preserve rotations longer than 180 degrees when explicitly requested.
        # Interpolating between the end orientations would take the short way; only without via points
        long_rv = (np.asarray(rv, float) if a.get("rotate_deg") is not None and a.get("orient") is None
                   and not a["via"] and float(np.linalg.norm(rv)) > np.pi + 1e-6 else None)
        # the straight segments (TCP increments), worked out once
        segs = []
        p_prev, R_prev = g0, R0
        for k_seg, (p, R, what) in enumerate(poses):
            L = float(np.linalg.norm(p - p_prev))
            A = float(np.degrees((R * R_prev.inv()).magnitude()))
            the_long = long_rv if k_seg == 0 and long_rv is not None else None
            if the_long is not None:
                A = float(np.degrees(np.linalg.norm(the_long)))
            n = max(1, int(np.ceil(max(L / self.cfg.step_m, A / self.cfg.step_deg))))
            sl_r = Slerp([0.0, 1.0], Rotation.concatenate([R_prev, R]))
            if the_long is not None:
                sl_r = (lambda u, _R=R_prev, _v=the_long: Rotation.from_rotvec(_v * u) * _R)    # noqa: E731
            tcps, rots = [tcp_of_pose(p_prev, R_prev)], [R_prev]
            for i in range(1, n + 1):
                Ri = sl_r(i / n)
                rots.append(Ri)
                tcps.append(tcp_of_pose(p_prev + (p - p_prev) * i / n, Ri))
            dps = [tcps[i] - tcps[i - 1] for i in range(1, n + 1)]
            rvs = [np.degrees((rots[i] * rots[i - 1].inv()).as_rotvec()) for i in range(1, n + 1)]
            segs.append({"dps": dps, "rvs": rvs, "goal_t": tcp_of_pose(p, R), "R": R, "p": p, "what": what, "turn_deg": A})
            p_prev, R_prev = p, R
        straight_in = a.get("approach") is not None          # the last segment is the straight way in: keep it straight

        def reaches(q_end, sg):
            pe, re = b.tcp_of(side, q_end)
            return (float(np.linalg.norm(pe - sg["goal_t"])) * 1000 <= self.cfg.arrive_tolerance_mm
                    and float(np.degrees((sg["R"] * re.inv()).magnitude())) <= 3.0), pe, re

        qs: list[np.ndarray] = []
        starts = []                                           # (len(qs), q) at each segment's start
        k = 0
        while k < len(segs):
            sg = segs[k]
            starts.append((len(qs), q.copy()))
            seg = b.arm_path_to(side, sg["dps"], sg["rvs"], q14=q, limit=10 ** 5)
            q_full = q.copy()
            q_full[sl] = seg[-1]
            ok, pe, re = reaches(q_full, sg)
            if not ok:
                alt = None                                   # (_repose: subsumed by _global_to, whose seeds include the arm now)
                if alt is not None:
                    # another arm posture (elbow / wrist) for the same hand pose reaches it: change posture there, then
                    # go on straight
                    seg, q_full, n_change = alt
                    extra.setdefault("arm_posture_change", []).append(
                        f"the arm changes its posture (elbow and wrist) before the way to {sg['what']} ({n_change} "
                        f"steps, the hand off the straight line meanwhile; covered by the checks"
                        f"{'' if _no_clearance(self) else ' and the clearance report'})")
                    qs += [np.asarray(x, float) for x in seg]
                    q = q_full
                    k += 1
                    continue
                # Try a joint-space transition to another IK branch, then resume the straight path.
                j = k - 1 if (straight_in and k == len(segs) - 1 and k >= 1) else k
                n0, q_j = starts[j]
                alt = None if getattr(self, "_no_global", False) else self._global_to(side, q_j, segs[j], segs[j + 1:], reaches)
                if alt is not None:
                    path, q_full, n_move, big = alt
                    del qs[n0:]
                    qs += path
                    q = q_full
                    extra.setdefault("arm_posture_change", []).append(
                        f"the hand goes to {segs[j]['what']} by a joint-space move (not a straight line): the arm takes "
                        f"another posture that reaches it, turning its joints by up to {big:.0f} deg on the way, so the "
                        f"arm and hand sweep a wider space than a straight move; covered by the checks"
                        f"{'' if _no_clearance(self) else ' and the clearance report'}")
                    break
                # Report the closest point along the path, including its start, and the joints near limits there. A solver can drift away after reaching a limit.
                seg_all = [q[sl]] + [np.asarray(x, float) for x in seg]
                best = (float(np.linalg.norm(pe - sg["goal_t"])), pe, re, q_full[sl], len(seg_all) - 1)
                for i_k, qk in enumerate(seg_all):
                    qq = q.copy()
                    qq[sl] = qk
                    pk, rk = b.tcp_of(side, qq)
                    dk = float(np.linalg.norm(pk - sg["goal_t"]))
                    if dk < best[0] - 1e-6:
                        best = (dk, pk, rk, qk, i_k)
                _, pe, re, q_best, i_best = best
                near = self._limits_at(side, q_best)
                miss_mm = float(np.linalg.norm(pe - sg["goal_t"])) * 1000
                miss_deg = float(np.degrees((sg["R"] * re.inv()).magnitude()))
                # Distinguish an infeasible segment from an unreachable endpoint.
                p_from = g0 if k == 0 else segs[k - 1]["p"]
                R_from = R0 if k == 0 else segs[k - 1]["R"]
                seg_cm = float(np.linalg.norm(sg["p"] - p_from)) * 100
                seg_deg = float(sg.get("turn_deg", np.degrees((sg["R"] * R_from.inv()).magnitude())))
                end_ok = self._pose_comfort(side, target, appr, R_end, R0, off0) is not None
                frac = i_best / max(1, len(seg_all) - 1)
                what_fails = (f"out of reach with this hand orientation on the way to {sg['what']} (that straight part: "
                              f"{seg_cm:.1f} cm while turning {seg_deg:.0f} deg): the closest the arm gets, "
                              f"{frac:.0%} of the way along it, puts the reference point at "
                              f"{_r(sg['p'] + (pe - sg['goal_t']))} ({miss_mm / 10:.1f} cm and {miss_deg:.0f} deg short)"
                              + (f", there with {', '.join(near)}" if near else ""))
                if end_ok:
                    tail = ("; the end pose itself is reachable (an arm posture holds it within the joint limits): what "
                            "fails is this straight way to it. Turning at an open point first and moving after (`via` "
                            "with `rotate_deg`, or separate moves), or several shorter moves, take other ways there; "
                            "nothing moved")
                else:
                    tail = ("; the end pose itself is out of reach with this hand orientation (no arm posture found "
                            "holds it within the joint limits); nothing moved. Turn the hand another way, use the other "
                            "hand, or choose a nearer point")
                return {"ok": False, "hand": side, "stop": "refused", "steps": "0", "detail": what_fails + tail,
                        "end_pose_reachable": end_ok,
                        "reference": ref_label, "reference_start": _r(g0), "target": _r(target),
                        "_pose": (target, appr, R_end, R0, off0, g0), "_end_ok": end_ok}
            qs += [np.asarray(x, float) for x in seg]
            q = q_full
            k += 1
        # Split joint jumps before checking whether a change in arm posture takes the hand off the requested line.
        qs, jumps = self._split_jumps(q_begin[sl], qs)
        if len(qs) > MAX_PATH_WAYPOINTS:
            return {"ok": False, "error": f"the motion needs {len(qs)} waypoints (limit {MAX_PATH_WAYPOINTS}); move in parts"}
        swing = self._swing(side, q_begin, qs, g0, snap.tcp_p[side], R0, [g0] + [p[0] for p in poses])
        if jumps:
            extra["joint_jumps"] = (f"the arm's joints jump on this way ({', '.join(jumps[:3])}); the jumps are split into "
                                    f"steps of at most {getattr(b, 'max_path_seg_deg', 8.0):g} deg")
        if swing["off_line_m"] > self.cfg.max_off_line_m:
            words = (f"on this way the arm changes its posture ({swing['joints']}) and the reference point leaves the "
                     f"straight way by up to {swing['off_line_m'] * 100:.1f} cm ({swing['at']:.0%} of the way, near "
                     f"{_r(swing['where'])})")
            if not a.get("allow_arm_swing"):
                return {"ok": False, "hand": side, "stop": "refused", "steps": "0",
                        "detail": (words + "; refused so that the arm does not swing unannounced: `allow_arm_swing` true "
                                   "accepts this way (" + ("the robot checks cover it" if _no_clearance(self) else
                                                           "the robot checks and the clearance report cover it")
                                   + "); shorter moves, "
                                   "another hand orientation or `via` points give other ways; nothing moved"),
                        "reference": ref_label, "reference_start": _r(g0), "target": _r(target), **extra,
                        "_pose": (target, appr, R_end, R0, off0, g0), "_end_ok": True, "_swing": True}
            extra["arm_swing"] = words + " (allowed by allow_arm_swing)"
        elif swing["big"]:
            extra["large_joint_turns"] = f"{swing['joints']} on this way (the hand stays within {swing['off_line_m'] * 100:.1f} cm of the straight way)"
        hand_rows = None
        if tgt is not None:
            hand_rows = [self._route_at(tgt["route"], (k + 1) / len(qs)) for k in range(len(qs))]
        if at_now is not None:
            extra["reference_at"] = self._reference_at_words(side, snap, at_now, ref_at, ref_h, g0, target, R_end, R0)
        elif not shape and g.split_at(g.split_offset(a.get("reference"))[0])[0] in (None, "posture"):
            # the posture's reference at other values of its parameter, from the library
            by_value = self.reference_by_value(side, self.posture_now(side, snap)[0])
            if by_value:
                extra["reference_by_value"] = by_value
        return {"ok": True, "side": side, "qs": qs, "hand_rows": hand_rows, "ref_h": ref_h, "ref_label": ref_label,
                "g0": g0, "target": target, "tcp_goal": tcp_of_pose(target, R_end), "R_goal": R_end, "shape": tgt,
                "extra": extra, "spec": a}

    def _reference_at_words(self, side, snap, at_now, value, ref_h, g0, target, R_end, R0) -> dict[str, Any]:
        """move_palm `reference_at`: the hand keeps its shape; the point where the posture's
        reference will be at `value` goes to the target. Where the reference at the value now is and where the one at
        `value` is, base frame, at the start and at the planned end; the shift between them along the hand's axes; and
        how far the posture's own axes would turn by that value (orient keeps using the axes of the shape now)."""
        now_h, v_now, name = at_now
        shift = np.asarray(ref_h, float) - np.asarray(now_h, float)
        _, rot0 = g.hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
        rot_end = (R_end * R0.inv()).as_matrix() @ rot0
        out: dict[str, Any] = {
            "posture": name, "value": value, "value_now": None if v_now is None else round(float(v_now), 1),
            "shift_mm": _r(g.hand_axes_matrix(side) @ shift * 1000, 1),
            "shift_axes": "thumb side, palm normal, finger direction (fixed to the hand)",
            "reference_now_start": _r(g0 - rot0 @ shift), "reference_at_value_start": _r(g0),
            "reference_now_end_planned": _r(np.asarray(target, float) - rot_end @ shift),
            "reference_at_value_end_planned": _r(target),
            "note": (f"the hand keeps its shape: the target is where the {name} reference will be once the posture is at "
                     f"{value:g}; `reference_now_*` is its reference without reference_at, at value_now "
                     f"({'unknown' if v_now is None else f'{v_now:g}'}: the commanded value, or the one shape_on_the_way "
                     f"sets; a diameter posture's object diameter)"),
        }
        try:      # how far the posture's own axes turn between the value now and `value` (facts; orient uses the now ones)
            a0 = self.posture_axes_hand(side, (name, v_now)) if v_now is not None else {}
            a1 = self.posture_axes_hand(side, (name, value))
            turn = {k: round(float(np.degrees(np.arccos(np.clip(
                np.asarray(a0[k], float) @ np.asarray(a1[k], float)
                / (np.linalg.norm(a0[k]) * np.linalg.norm(a1[k])), -1, 1)))), 1)
                for k in a0 if k in a1}
            if turn:
                out["axes_turn_deg_by_then"] = turn
        except Exception:  # noqa: BLE001 - facts for the report only
            pass
        return out

    def _by_base(self, side, a, g0, ref_label) -> tuple[np.ndarray, str | None]:
        """Where a relative `by` is added: the previous move_palm target of this hand when that move arrived with the same
        reference and nothing has moved since (and the reference point measures within 1.5 cm of it), else where the
        reference point measures now. (base, words or None)."""
        lt = self.state.last_target.get(side)
        if not lt or a.get("shape_on_the_way") or lt.get("motions") != self.state.motions or lt.get("reference") != ref_label:
            return g0, None
        t = np.asarray(lt["target"], float)
        gap = float(np.linalg.norm(t - g0))
        if gap > 0.015:
            return g0, None
        return t, (f"the previous move's target {_r(t)} (it arrived and nothing has moved since; the reference point "
                   f"measures {gap * 1000:.1f} mm from it, the arm's holding error, which is not added to this move)")

    def _split_jumps(self, q0, qs) -> tuple[list[np.ndarray], list[str]]:
        """The joint path with every step larger than the path's step limit (backend max_path_seg_deg) cut into equal
        joint-space steps, and the jumps found, as words."""
        lim = float(getattr(self.backend, "max_path_seg_deg", 8.0))
        out, words, prev = [], [], np.asarray(q0, float)
        n = len(qs)
        for k, qk in enumerate(qs):
            qk = np.asarray(qk, float)
            d = np.degrees(np.abs(qk - prev))
            if float(d.max()) > lim + 1e-6:
                m = int(np.ceil(float(d.max()) / lim))
                out += [prev + (qk - prev) * i / m for i in range(1, m)]
                j = int(np.argmax(d))
                words.append(f"J{j + 1} {float(d[j]):.0f} deg at {k / max(1, n):.0%} of the way")
            out.append(qk)
            prev = qk
        return out, words

    def _swing(self, side, q14, qs, g0, tcp0, R0, line) -> dict[str, Any]:
        """How far the reference point leaves the planned straight segments (`line`: its start and the points it passes)
        along the joint path, where, and the arm joints that turn more than 120 deg on the way."""
        b = self.backend
        off_tcp = R0.inv().apply(np.asarray(g0, float) - np.asarray(tcp0, float))
        sl = _sl(side)
        L = [np.asarray(p, float) for p in line]
        worst, at, where = 0.0, 0.0, np.asarray(g0, float)
        q0 = np.asarray(q14, float)[sl]
        turn = np.zeros(7)
        for i, qk in enumerate(qs):
            qq = np.asarray(q14, float).copy()
            qq[sl] = qk
            pk, rk = b.tcp_of(side, qq)
            ref = pk + rk.apply(off_tcp)
            d = min(_point_segment(ref, L[j], L[j + 1]) for j in range(len(L) - 1)) if len(L) > 1 else \
                float(np.linalg.norm(ref - L[0]))
            if d > worst:
                worst, at, where = d, (i + 1) / max(1, len(qs)), ref
            turn = np.maximum(turn, np.degrees(np.abs(np.asarray(qk, float) - q0)))
        big = [j for j in range(7) if turn[j] > 120.0]      # (a reach from the reset turns joints by 60-90 deg)
        q_end = np.degrees(np.asarray(qs[-1], float)) if qs else np.degrees(q0)
        words = ", ".join(f"J{j + 1} {np.degrees(q0[j]):.0f} -> {q_end[j]:.0f} deg (turning up to {turn[j]:.0f})"
                          for j in (big or [int(np.argmax(turn))]))
        return {"off_line_m": float(worst), "at": float(at), "where": where, "big": big, "joints": words}

    def _limits_at(self, side, q7, margin_deg: float = 3.0) -> list[str]:
        """Joints of this arm posture (rad) within `margin_deg` of their limits, as words (facts for a refusal)."""
        lims = getattr(self.backend, "arm_joint_limits_deg", None)
        if lims is None:
            return self.backend.near_joint_limits(side)
        lo, hi = (np.asarray(v, float) for v in lims(side))
        d = np.degrees(np.asarray(q7, float))
        out = []
        for i in range(7):
            for lim, end in ((lo[i], "lower"), (hi[i], "upper")):
                if abs(d[i] - lim) <= margin_deg:
                    what = " (the elbow straight: the arm fully stretched)" if (i == 3 and end == "upper") else ""
                    out.append(f"J{i + 1} at {d[i]:.0f} deg, its {end} limit {lim:.0f}{what}")
        return out

    def _repose(self, side, q, dps, rvs, goal_t, R_goal, tries: int = 8):
        """When the straight way from this arm posture cannot reach: the same hand pose held by another arm posture
        (seeds: the wrist unwound, the working posture, both mixed, a few random ones), from which the straight way
        does reach. Returns (joint waypoints: the change of posture then the straight way, the final 14 joints, the
        number of posture-change steps), or None."""
        from we_robot.body import _fk, predict_arm

        b = self.backend
        sl = _sl(side)
        lo, hi = (np.radians(v) for v in b.arm_joint_limits_deg(side))
        lim = (lo, hi)
        wrist = b.wrist_envelope() if hasattr(b, "wrist_envelope") else None
        rest = np.radians(getattr(b, "REST_DEG", {}).get(side, np.degrees(q[sl])))
        cur = q[sl].copy()
        unwound = cur.copy()
        unwound[5], unwound[6] = 0.0, 0.0
        mixed = np.r_[cur[:4], rest[4:]]
        rng = np.random.default_rng(7)
        seeds = [unwound, rest, mixed] + [lo + (hi - lo) * rng.uniform(0.2, 0.8, 7) for _ in range(max(0, tries - 3))]
        p_t, r_t = _fk(b.kin, side, q)
        for seed in seeds:
            qs_ = q.copy()
            qs_[sl] = np.clip(seed, lo, hi)
            for _ in range(40):                        # the same hand pose from this seed
                p_n, r_n = _fk(b.kin, side, qs_)
                dp, rv = p_t - p_n, (r_t * r_n.inv()).as_rotvec()
                if np.linalg.norm(dp) < 5e-4 and np.linalg.norm(rv) < np.radians(0.5):
                    break
                dp = dp * min(1.0, 0.03 / max(np.linalg.norm(dp), 1e-9))
                rv = rv * min(1.0, np.radians(15) / max(np.linalg.norm(rv), 1e-9))
                qs_ = predict_arm(b.kin, side, qs_, dp, np.degrees(rv), limits=lim, null_gain=0.05, wrist=wrist,
                                  rest=b.ik_rest(side) if hasattr(b, "ik_rest") else None)
            p_n, r_n = _fk(b.kin, side, qs_)
            if np.linalg.norm(p_t - p_n) > 0.002 or np.degrees((r_t * r_n.inv()).magnitude()) > 1.0:
                continue
            if np.abs(qs_[sl] - cur).max() < np.radians(5):
                continue                                # no other posture: the same one
            seg = b.arm_path_to(side, dps, rvs, q14=qs_, limit=10 ** 5)
            q_end = qs_.copy()
            q_end[sl] = seg[-1]
            pe, re = b.tcp_of(side, q_end)
            if (float(np.linalg.norm(pe - goal_t)) * 1000 > self.cfg.arrive_tolerance_mm
                    or float(np.degrees((R_goal * re.inv()).magnitude())) > 3.0):
                continue
            n = max(1, int(np.ceil(np.degrees(np.abs(qs_[sl] - cur).max()) / 5.0)))
            change = [cur + (qs_[sl] - cur) * k / n for k in range(1, n + 1)]
            return change + [np.asarray(x, float) for x in seg], q_end, n
        return None

    def _global_to(self, side, q, sg, rest_segs, reaches, seeds_n: int = 14, good_deg: float = 45.0):
        """The arm posture that holds `sg`'s end pose, found from many seeds (the working posture, the arm now, random
        ones across the joint ranges), from which the remaining segments go straight; the joint-space move there plus
        those segments. The candidate needing the least joint motion wins. None when no seed works."""
        from we_robot.body import _fk, predict_arm

        b = self.backend
        sl = _sl(side)
        lo, hi = (np.radians(v) for v in b.arm_joint_limits_deg(side))
        wrist = b.wrist_envelope() if hasattr(b, "wrist_envelope") else None
        rest = np.radians(getattr(b, "REST_DEG", {}).get(side, np.degrees(q[sl])))
        rng = np.random.default_rng(11)
        seeds = [q[sl].copy(), rest] + [lo + (hi - lo) * rng.uniform(0.05, 0.95, 7) for _ in range(seeds_n)]
        p_t, R_t = sg["goal_t"], sg["R"]
        best = None
        for seed in seeds:
            qs_ = q.copy()
            qs_[sl] = np.clip(seed, lo, hi)
            for _ in range(60):
                p_n, r_n = _fk(b.kin, side, qs_)
                dp, rv = p_t - p_n, (R_t * r_n.inv()).as_rotvec()
                if np.linalg.norm(dp) < 5e-4 and np.linalg.norm(rv) < np.radians(0.5):
                    break
                dp = dp * min(1.0, 0.03 / max(np.linalg.norm(dp), 1e-9))
                rv = rv * min(1.0, np.radians(15) / max(np.linalg.norm(rv), 1e-9))
                qs_ = predict_arm(b.kin, side, qs_, dp, np.degrees(rv), iters=10, limits=(lo, hi), null_gain=0.05,
                                  wrist=wrist)
            ok, _, _ = reaches(qs_, sg)
            if not ok:
                continue
            path_rest, q_end, good = [], qs_.copy(), True
            for sg2 in rest_segs:
                seg = b.arm_path_to(side, sg2["dps"], sg2["rvs"], q14=q_end, limit=10 ** 5)
                q_end = q_end.copy()
                q_end[sl] = seg[-1]
                if not reaches(q_end, sg2)[0]:
                    good = False
                    break
                path_rest += [np.asarray(x, float) for x in seg]
            if not good:
                continue
            cost = float(np.abs(qs_[sl] - q[sl]).max())
            if best is None or cost < best[0]:
                best = (cost, qs_.copy(), path_rest, q_end)
            if cost < np.radians(good_deg):
                break                                   # a small enough change: no need to look further
        if best is None:
            return None
        _, q_g, path_rest, q_end = best
        cur = q[sl]
        n = max(1, int(np.ceil(np.degrees(np.abs(q_g[sl] - cur).max()) / 5.0)))
        move = [cur + (q_g[sl] - cur) * i / n for i in range(1, n + 1)]
        return move + path_rest, q_end, n, float(np.degrees(np.abs(q_g[sl] - cur).max()))

    # ── checking, reporting and flying one or two planned arms ───────────

    def run_paths(self, plans: dict[str, dict], a: dict[str, Any], note: str) -> dict[str, Any]:
        b = self.backend
        assume, err = self.parse_assume(a.get("assume"))
        if err:
            return {"ok": False, "error": err}
        snap = b.snapshot(with_images=False)
        q_now = b.arm_now().copy()
        hands_now = {s: np.radians(np.asarray(snap.hand_deg[s], float)) for s in ("left", "right")}
        n = max(len(p["qs"]) for p in plans.values())
        arm_paths = {s: _resample(q_now[_sl(s)], p["qs"], n) for s, p in plans.items()}
        hand_paths = {s: _resample(snap.hand_deg[s], p["hand_rows"], n) for s, p in plans.items() if p.get("hand_rows")}
        rows = [(q_now.copy(), hands_now)]
        for k in range(n):
            qk = rows[-1][0].copy()
            for s, qs in arm_paths.items():
                qk[_sl(s)] = qs[k]
            hk = dict(rows[-1][1])
            for s, hs in hand_paths.items():
                hk[s] = np.radians(hs[k])
            rows.append((qk, hk))
        why = self._waypoint_jump(rows) or b.check_path(rows)
        clear = self.clearance_of(rows, list(plans), assume)
        dry = bool(a.get("dry_run"))
        per = {}
        if dry or why:
            for s, p in plans.items():
                pe, re = b.tcp_of(s, rows[-1][0])
                x, y, z, w = re.as_quat()
                hd = dict(snap.hand_deg)
                if s in hand_paths:
                    hd[s] = np.asarray(hand_paths[s][-1], float)
                snap_end = dataclasses.replace(snap, tcp_p={**snap.tcp_p, s: pe}, tcp_q={**snap.tcp_q, s: np.array([w, x, y, z])},
                                               hand_deg=hd)
                lo, hi = b.arm_joint_limits_deg(s)
                jd = np.degrees(rows[-1][0][_sl(s)])
                near = [f"J{k + 1} at {jd[k]:.0f} deg (limits {lo[k]:.0f}..{hi[k]:.0f})" for k in range(7)
                        if jd[k] > hi[k] - 10 or jd[k] < lo[k] + 10]
                per[s] = {"reference": p["ref_label"], "reference_start": _r(p["g0"]), "target": _r(p["target"]),
                          "reference_end_planned": _r(g.to_base(snap_end, s, p["ref_h"])), "joints_end_deg": _r(jd, 1),
                          **({"joints_near_limits_at_end": near} if near else {}),
                          "lowest_tip_over_table_cm_at_end": round(g.lowest_tip_over_table(snap_end, s) * 100, 1),
                          **p["extra"], **({"shape_on_the_way": _shape_words(p["shape"])} if p.get("shape") else {})}
            base = {"waypoints": n, **({"clearance": clear} if clear else {})}
            if dry:
                return {"ok": not why, "dry_run": True, "would_be_refused": bool(why), "detail": why, **base, "per_hand": per}
            return {"ok": False, "stop": "refused", "steps": "0", "detail": f"{why}; nothing moved", **base, "per_hand": per}
        # the holding error while the arm follows, read before the motion: a stop on contact holds with it
        e_start = {s: np.asarray(b.holding_offset(s), float) for s in plans}
        out = b.step_path(arm_paths, hand_paths or None, note=note)
        stop, detail = "arrived", ""
        stopped_side = None
        if out.safety_stop:
            self.state.safety_stopped = True
            stop, detail = "safety_stop", out.refusal
        elif not out.executed:
            stop, detail = "refused", out.refusal
        elif out.detail.get("refused_after_waypoints"):
            stop, detail = "ended_short", (f"the step service refused the rest of the path after "
                                           f"{out.detail['refused_after_waypoints']} of {out.detail['of']} waypoints had run: {out.refusal}")
        elif out.detail.get("last_stop"):
            ls = out.detail["last_stop"]
            stopped_side = (ls.get("joint") or "").split(" ")[0] if ls.get("joint") else None
            sides = [stopped_side] if stopped_side in plans else list(plans)
            near = [x for s in sides for x in b.near_joint_limits(s, margin_deg=self.cfg.limit_classify_deg)]
            what = (f"the arm stopped following {int(ls.get('progress', 0) * 100)}% of the way ({ls.get('joint')} lagged "
                    f"{ls.get('lag_deg')} deg, the hand {ls.get('lag_mm')} mm)")
            at_limit, others = split_near(ls.get("joint"), near)
            if at_limit:
                stop, detail = "stopped_at_joint_limit", f"{what} with {', '.join(at_limit)}"
            else:
                # Only the lagging joint matters for limit classification. Otherwise use stop_on_contact.
                stop = "stopped_on_contact" if a.get("stop_on_contact") else "ended_short"
                detail = (f"{what}; {ls.get('joint')} is not near a limit, so something held the arm"
                          + (f" (also near a limit: {', '.join(others)})" if others else ""))
        if out.executed:
            self.state.motions += 1
        end = b.snapshot(with_images=False)
        if end.faults:
            self.state.safety_stopped = True
            stop, detail = "safety_stop", "; ".join(end.faults)
        ls_ = out.detail.get("last_stop") or {}
        if stop in ("stopped_at_joint_limit", "ended_short", "stopped_on_contact") and float(ls_.get("progress", 0)) >= 0.99 \
                and len(plans) == 1 and not hand_paths:
            # A stall at the endpoint still counts as arrival when the reference point reached the target.
            (s_, p_), = plans.items()
            if float(np.linalg.norm(g.to_base(end, s_, p_["ref_h"]) - p_["target"])) * 1000 <= self.cfg.arrive_tolerance_mm:
                stop, detail = "arrived", ""
        if stop == "arrived" and len(plans) == 1 and not hand_paths:
            (s, p), = plans.items()

            def off(sn):
                """The REFERENCE point's distance from its target (mm) and the hand's turn from the planned orientation
                (deg). Measure arrival at the requested reference point. An orientation error can shift a
                fingertip while the TCP stays on target."""
                ref_mm = float(np.linalg.norm(g.to_base(sn, s, p["ref_h"]) - p["target"])) * 1000
                turn = float(np.degrees((p["R_goal"] * _rot(sn.tcp_q[s]).inv()).magnitude()))
                return ref_mm, turn
            ref_mm, turn = off(end)
            if ref_mm > self.cfg.arrive_tolerance_mm:
                # the path ran without a stall but ended a little off (holding error, or the hand turned off the
                # planned orientation): one corrective step to the planned TCP pose, position and orientation
                r_cur = _rot(end.tcp_q[s])
                corr = b.arm_path_to(s, [p["tcp_goal"] - end.tcp_p[s]], [np.degrees((p["R_goal"] * r_cur.inv()).as_rotvec())])
                fix = b.step_arm_path(s, corr, note="move_palm correction")
                if fix.executed:
                    end = b.snapshot(with_images=False)
                    ref_mm, turn = off(end)
                if fix.safety_stop or end.faults:
                    self.state.safety_stopped = True
                    stop, detail = "safety_stop", fix.refusal or "; ".join(end.faults)
                elif ref_mm > self.cfg.arrive_tolerance_mm:
                    stop, detail = ("stopped_on_contact" if a.get("stop_on_contact") else "ended_short",
                                    f"the reference point ended {ref_mm:.0f} mm from its target (the hand {turn:.1f} deg "
                                    f"off the planned orientation)")
        held_at_contact = None
        if stop in ("stopped_on_contact", "stopped_at_joint_limit", "ended_short") and out.executed:
            # Keep the last command after a partial stop. Resetting to measured joints can release pressure abruptly. Report any remaining press even when the backend did not flag a stall.
            held_at_contact = {}
            for s in plans:
                pr = b.press_after_stop(s, e_start[s]) if hasattr(b, "press_after_stop") else None
                held_at_contact[s] = pr["words"] if pr else "the arm keeps its last command"
        for s, p in plans.items():
            if p.get("shape"):
                t = p["shape"]
                if stop == "arrived":
                    self.state.posture[s] = (t["posture"], t["value"])
                    self.state.thumb_stage.pop(s, None)
                    if t.get("diameter") is not None:
                        self.set_object_diameter(s, t["posture"], t["diameter"])
                else:
                    self.state.posture.pop(s, None)       # somewhere along the route: let the state infer it
        for s, p in plans.items():
            # a later relative move builds on this target while nothing else moves
            if stop == "arrived":
                self.state.last_target[s] = {"target": [float(x) for x in p["target"]], "reference": p["ref_label"],
                                             "motions": self.state.motions}
            else:
                self.state.last_target.pop(s, None)
        for s, p in plans.items():
            g1 = g.to_base(end, s, p["ref_h"])
            cam = g.wrist_camera_over_table(end, s)
            per[s] = {"reference": p["ref_label"], "reference_start": _r(p["g0"]), "reference_end": _r(g1),
                      "target": _r(p["target"]), "error_mm": round(float(np.linalg.norm(g1 - p["target"])) * 1000, 1),
                      "lowest_tip_over_table_cm": round(g.lowest_tip_over_table(end, s) * 100, 1),
                      **({"wrist_camera_over_table_cm": round(cam * 100, 1)} if cam is not None else {}),
                      **({"after_stop": held_at_contact[s]} if held_at_contact and s in held_at_contact else {}),
                      **p["extra"], **({"shape_on_the_way": _shape_words(p["shape"])} if p.get("shape") else {})}
        return {"ok": stop in ("arrived", "stopped_on_contact", "stopped_at_joint_limit", "ended_short"),
                "stop": stop, "detail": detail, "steps": f"1 path of {n}", "per_hand": per,
                **({"clearance": clear} if clear else {}), "_trajectory": "continuous", "_last_stop": out.detail.get("last_stop")}

    def _waypoint_jump(self, rows) -> str:
        """Return the reason a waypoint would exceed the joint step limit, or an empty string."""
        lim = float(self.cfg.max_waypoint_deg)
        n = len(rows) - 1
        for k in range(1, len(rows)):
            d = float(np.degrees(np.abs(np.asarray(rows[k][0]) - np.asarray(rows[k - 1][0])).max()))
            if d > lim + 1e-6:
                return (f"an arm joint would move {d:.1f} deg between two waypoints, over the step service's limit of "
                        f"{lim:g} deg per waypoint (at {k} of {n} along the way)")
        return ""

    def run_until_blocked(self, side: str, plan: dict, a: dict[str, Any], step_m: float) -> dict[str, Any]:
        """`until_blocked_mm`: the planned way
        executed in measured steps. Two consecutive slow steps or a backend stall indicate a block.
        A slow final step alone is reported as unconfirmed. Keep the last command unless a positive
        press_mm requests a hold target along the path. Report a shortened path as cut_short."""
        import re

        b = self.backend
        snap = b.snapshot(with_images=False)
        q_now = b.arm_now().copy()
        hands_now = {s: np.radians(np.asarray(snap.hand_deg[s], float)) for s in ("left", "right")}
        qs = [np.asarray(x, float) for x in plan["qs"]]
        sl = _sl(side)

        def rows_of(qs_):
            rows = [(q_now.copy(), hands_now)]
            for qk in qs_:
                r = rows[-1][0].copy()
                r[sl] = qk
                rows.append((r, hands_now))
            return rows
        cut_note = None
        why = self._waypoint_jump(rows_of(qs)) or b.check_path(rows_of(qs))
        if why:
            m = re.search(r"\(at (\d+) of (\d+) along the way\)", why)
            k_bad = int(m.group(1)) if m else 0
            if k_bad > 1:
                cut_note = (f"the way is flown only to waypoint {k_bad - 1} of {len(qs)}: beyond it {why}")
                qs = qs[:k_bad - 1]
                why = self._waypoint_jump(rows_of(qs)) or b.check_path(rows_of(qs))
        assume, err = self.parse_assume(a.get("assume"))
        if err:
            return {"ok": False, "error": err}
        clear = self.clearance_of(rows_of(qs), [side], assume)
        q0 = q_now.copy()
        tcp0, R0 = b.tcp_of(side, q0)
        g0 = np.asarray(plan["g0"], float)
        off_tcp = R0.inv().apply(g0 - tcp0)

        def ref_at(qk):
            qq = q0.copy()
            qq[sl] = qk
            pk, rk = b.tcp_of(side, qq)
            return pk + rk.apply(off_tcp)
        planned = [g0] + [ref_at(qk) for qk in qs]
        base = {"until_blocked": {"step_mm": round(step_m * 1000, 1), "steps_planned": len(qs),
                                  "rule": (f"a step whose reference point moves less than "
                                           f"{self.cfg.until_blocked_ratio:.0%} of its commanded travel along the way is "
                                           f"where something held the hand")},
                **({"clearance": clear} if clear else {}), **({"cut_short": cut_note} if cut_note else {})}
        if why or not qs:
            rep = {"ok": False, "stop": "refused", "steps": "0", "detail": f"{why or 'no waypoint passes the checks'}; nothing moved",
                   **base}
            return {**rep, **({"dry_run": True, "would_be_refused": True} if a.get("dry_run") else {})}
        if a.get("dry_run"):
            return {"ok": True, "dry_run": True, "would_be_refused": False, "detail": "", "hand": side, **base,
                    "reference": plan["ref_label"], "reference_start": _r(g0), "target": _r(plan["target"]),
                    "planned_end": _r(planned[-1]), **plan["extra"]}
        stop, detail, log, blocked = "arrived", "", [], None
        k_sent = 0
        cur = b.snapshot(with_images=False)
        g_prev = g.to_base(cur, side, plan["ref_h"])
        first_held = None   # (k, g_prev, g_now, cmd_mm, moved_mm) of a held step not yet confirmed by the next one
        # the arm's holding error while it follows: read after each step the hand followed, and carried
        # by the confirming step and the hold after the contact. Read while the hand is held, the error contains the
        # push of the steps before (the command was built on the held target: each held step added its whole lag again)
        e_free = np.asarray(b.holding_offset(side), float)
        for k, qk in enumerate(qs, 1):
            out = b.step_path({side: [qk]}, None, note=f"move_palm until blocked {k}/{len(qs)}",
                              **({"offsets": {side: e_free}} if first_held is not None else {}))
            if out.safety_stop:
                self.state.safety_stopped = True
                stop, detail = "safety_stop", out.refusal
                break
            if not out.executed:
                stop, detail = "refused", out.refusal
                break
            if k == 1:
                self.state.motions += 1
            now = b.snapshot(with_images=False)
            if now.faults:
                self.state.safety_stopped = True
                stop, detail = "safety_stop", "; ".join(now.faults)
                break
            g_now = g.to_base(now, side, plan["ref_h"])
            d_cmd = planned[k] - planned[k - 1]
            cmd_mm = float(np.linalg.norm(d_cmd)) * 1000
            moved_mm = float((g_now - g_prev) @ (d_cmd / max(np.linalg.norm(d_cmd), 1e-12))) * 1000 if cmd_mm > 0.3 else None
            log.append([round(cmd_mm, 2), None if moved_mm is None else round(moved_mm, 2)])
            slow = moved_mm is not None and cmd_mm >= 0.5 and moved_mm < self.cfg.until_blocked_ratio * cmd_mm
            stalled = bool(out.detail.get("last_stop"))
            # Compliance can absorb the first step from rest. Require two consecutive slow steps or a backend stall and use the first slow step as the contact location.
            if slow and not stalled and first_held is None:
                # Advance to the next waypoint to distinguish contact from normal tracking lag. Repeating the same command cannot establish that distinction.
                first_held = (k, g_prev, g_now, cmd_mm, moved_mm)
                g_prev = g_now
                continue
            if not (slow or stalled):
                first_held = None
                e_free = np.asarray(b.holding_offset(side), float)
            held = stalled or slow
            if held:
                k0, gp0, _, c0, m0 = first_held if (first_held is not None and slow) else (k, g_prev, g_now, cmd_mm, moved_mm)
                blocked = {"step": f"{k0}/{len(qs)}", "commanded_mm": round(c0, 1),
                           "moved_mm": None if m0 is None else round(m0, 1),
                           "confirmed_by_step": k if k != k0 else None,
                           "reference_at_contact": _r(gp0), "reference_now": _r(g_now),
                           "travelled_mm": round(float(np.linalg.norm(gp0 - g0)) * 1000, 1)}
                k_sent = k                       # the step whose command the arm holds now
                k, cmd_mm, moved_mm = k0, c0, m0
                stop = "blocked"
                detail = (f"the hand stopped following at step {k} of {len(qs)}: commanded {cmd_mm:.1f} mm along the way, "
                          f"the reference point moved {0.0 if moved_mm is None else moved_mm:.1f} mm; something holds the "
                          f"hand (the contact happened during this step, after {blocked['travelled_mm']:.0f} mm of travel)")
                break
            g_prev = g_now
        if stop == "arrived" and first_held is not None:
            # At the final waypoint there is no further step to confirm a possible obstruction.
            k0, gp0, gn0, c0, m0 = first_held
            blocked = {"step": f"{k0}/{len(qs)}", "commanded_mm": round(c0, 1),
                       "moved_mm": None if m0 is None else round(m0, 1), "confirmed_by_step": None,
                       "unconfirmed": "the last step of the way: no further step to confirm it",
                       "reference_at_contact": _r(gp0), "reference_now": _r(gn0),
                       "travelled_mm": round(float(np.linalg.norm(gp0 - g0)) * 1000, 1)}
            k_sent = k0
            k = k0
            stop = "blocked"
            detail = (f"the hand did not follow the last step of the way ({k0} of {len(qs)}: commanded {c0:.1f} mm, moved "
                      f"{0.0 if m0 is None else m0:.1f} mm); there was no further step to confirm it, so it is taken as held")
        after, hold = None, None
        if stop == "blocked" and not a.get("press_mm"):
            # touch and stay -- the arm keeps the command of the step that met the contact (at most one
            # step past it, with the holding error read while it followed); nothing is re-commanded, so nothing moves back
            now_b = b.snapshot(with_images=False)
            d_u = (planned[k] - planned[k - 1]) / max(float(np.linalg.norm(planned[k] - planned[k - 1])), 1e-12)
            contact = np.asarray(blocked["reference_at_contact"], float)
            s_cmd = float((planned[k_sent] - contact) @ d_u) * 1000
            s_now = float((g.to_base(now_b, side, plan["ref_h"]) - contact) @ d_u) * 1000
            after = (f"stays as it met it: the arm keeps its last command ({s_cmd:.1f} mm past the contact point along the "
                     f"way, the step that met the contact and the one that confirmed it); the reference point measures "
                     f"{s_now:.1f} mm past it. Nothing moved back")
            hold = {"commanded_past_contact_mm": round(s_cmd, 1), "measured_past_contact_mm": round(s_now, 1),
                    "re_commanded": False}
        elif stop == "blocked":
            # press_mm asked: held that far past the contact, never behind the command the contact step left (no pull back)
            d_u = (planned[k] - planned[k - 1]) / max(float(np.linalg.norm(planned[k] - planned[k - 1])), 1e-12)
            s_cmd = float((planned[k_sent] - np.asarray(blocked["reference_at_contact"], float)) @ d_u) * 1000
            press = max(float(a.get("press_mm")), s_cmd)
            # Start at the last waypoint before contact, keep its orientation and add pressure along the path. Account for free tracking error without releasing the hold or following lateral slip.
            k_seed = k - 1                       # the last waypoint the hand followed (0 = where the motion began)
            q_seed = q0.copy()
            if k_seed >= 1:
                q_seed[sl] = qs[k_seed - 1]
            after, hold = self._press_after_contact(side, plan, np.asarray(blocked["reference_at_contact"], float),
                                                    planned[k] - planned[k - 1], press, q_seed=q_seed,
                                                    ref_seed=planned[k_seed], ref_of=ref_at, e_free=e_free)
            if self.state.safety_stopped:
                stop, detail = "safety_stop", after
        end = b.snapshot(with_images=False)
        g1 = g.to_base(end, side, plan["ref_h"])
        self.state.last_target.pop(side, None)
        cam = g.wrist_camera_over_table(end, side)
        return {"ok": stop in ("arrived", "blocked"), "hand": side, "stop": stop, "detail": detail,
                **({"blocked": blocked, "after_contact": after, **({"hold": hold} if hold else {})} if blocked else
                   {"note": "the hand followed every step: nothing held it on this way"} if stop == "arrived" else {}),
                "steps": f"{len(log)} of {len(qs)} steps of {step_m * 1000:.1f} mm", **base,
                "reference": plan["ref_label"], "reference_start": _r(g0), "reference_end": _r(g1),
                "target": _r(plan["target"]), "error_mm": round(float(np.linalg.norm(g1 - plan["target"])) * 1000, 1),
                "lowest_tip_over_table_cm": round(g.lowest_tip_over_table(end, side) * 100, 1),
                **({"wrist_camera_over_table_cm": round(cam * 100, 1)} if cam is not None else {}),
                **plan["extra"], "_step_log_mm": log}

    def _press_after_contact(self, side, plan, contact, d_step, press_mm: float, q_seed=None, ref_seed=None,
                             ref_of=None, e_free=None) -> tuple[str, dict]:
        """After contact, hold the arm with its reference point at `contact` (where it measured before the step in
        which the contact happened), the hand's orientation as planned there, nothing sideways -- plus `press_mm` along
        the way; never behind where the hand measures along the way (no spring-back), and when it measures past the
        press, held there (no further push). The joints are solved from the waypoint before the contact (`q_seed`,
        whose reference point is `ref_seed`), not from the measured arm (where it slid), and the command carries the
        holding error read while the arm still followed (`e_free`), not the push of the held steps. Without a seed
        (a direct call) the measured arm is the seed. (words for `after_contact`, the `hold` facts)."""
        b = self.backend
        sl = _sl(side)
        d = np.asarray(d_step, float)
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        contact = np.asarray(contact, float)
        now = b.snapshot(with_images=False)
        if now.faults:
            self.state.safety_stopped = True
            return "; ".join(now.faults), {}
        g_now = g.to_base(now, side, plan["ref_h"])
        q14 = b.arm_now().copy()

        def split(v):                                 # (along the way mm, sideways mm) of a base-frame offset
            v = np.asarray(v, float)
            s_ = float(v @ d)
            return s_ * 1000.0, float(np.linalg.norm(v - s_ * d)) * 1000.0

        s_meas, side_meas = split(g_now - contact)
        s_goal = max(float(press_mm), s_meas)
        goal = contact + d * s_goal / 1000.0
        if q_seed is None:
            q_seed, ref_seed = q14.copy(), g_now
        q_seed = np.asarray(q_seed, float)
        ref_seed = np.asarray(ref_seed, float)
        qs = b.arm_path_to(side, [goal - ref_seed], [np.zeros(3)], q14=q_seed)
        q_hold = np.asarray(qs[-1], float) if qs else q_seed[sl].copy()
        qh14 = q14.copy()
        qh14[sl] = q_hold
        qs14 = q14.copy()
        qs14[sl] = q_seed[sl]
        p_s, r_s = b.tcp_of(side, qs14)
        p_h, r_h = b.tcp_of(side, qh14)
        ref_cmd = (np.asarray(ref_of(q_hold), float) if ref_of is not None
                   else p_h + r_h.apply(r_s.inv().apply(ref_seed - p_s)))
        s_cmd, side_cmd = split(ref_cmd - contact)
        carried = e_free is not None and float(np.abs(np.asarray(e_free, float)).max()) > 0.0
        hold = {"commanded_past_contact_mm": round(s_cmd, 1), "commanded_sideways_of_contact_mm": round(side_cmd, 1),
                "commanded_turn_from_planned_deg": round(float(np.degrees((r_h * r_s.inv()).magnitude())), 1),
                "measured_past_contact_mm_before_hold": round(s_meas, 1),
                "measured_sideways_of_contact_mm_before_hold": round(side_meas, 1),
                "holding_error_carried": ("the one read while the arm still followed" if carried
                                          else "none (the arm held its command without error)")}
        q_cmd = b.arm_command_now(side) if hasattr(b, "arm_command_now") else None
        if q_cmd is not None:
            # Compare commanded and measured positions when the hold was computed.
            qc14 = q14.copy()
            qc14[sl] = q_cmd
            p_m, r_m = b.tcp_of(side, q14)
            p_c, r_c = b.tcp_of(side, qc14)
            ref_c = p_c + r_c.apply(r_m.inv().apply(g_now - p_m))
            hold["command_minus_measured_before_hold"] = {
                "reference_mm": _r((ref_c - g_now) * 1000, 1), "along_the_way_mm": round(split(ref_c - g_now)[0], 1),
                "sideways_mm": round(split(ref_c - g_now)[1], 1),
                "turn_deg": round(float(np.degrees((r_c * r_m.inv()).magnitude())), 2),
                "joints_deg": _r(np.degrees(q_cmd - q14[sl]), 2)}
        rows = [(q14.copy(), {s: np.radians(np.asarray(now.hand_deg[s], float)) for s in ("left", "right")})]
        rows.append((qh14, rows[0][1]))
        why = self._waypoint_jump(rows) or b.check_path(rows)

        def hold_measured(reason):
            fallback = b.hold_where_it_is(side, "move_palm until blocked: hold here (contact hold refused)")
            if fallback.safety_stop:
                self.state.safety_stopped = True
                return fallback.refusal or "safety gate latched", hold
            if not fallback.executed:
                return f"{reason}. Measured hold refused: {fallback.refusal}", hold
            return f"{reason}. The arm holds where it measures.", hold

        if why:
            return hold_measured(f"Holding {s_goal:.1f} mm past contact would be refused ({why})")
        note = ("move_palm until blocked: keep pressing %g mm" % press_mm) if press_mm > 0 else \
            "move_palm until blocked: hold at the contact"
        out = (b.hold_at(side, q_hold, e_free, note=note) if hasattr(b, "hold_at")
               else b.step_path({side: [q_hold]}, None, note=note))
        if out.safety_stop:
            self.state.safety_stopped = True
            return out.refusal or "safety gate latched", hold
        if not out.executed:
            return hold_measured(f"Contact hold refused: {out.refusal}")
        end = g.to_base(b.snapshot(with_images=False), side, plan["ref_h"])
        s_end, side_end = split(end - contact)
        hold.update({"measured_past_contact_mm": round(s_end, 1), "measured_sideways_of_contact_mm": round(side_end, 1)})
        what = "keeps pressing" if press_mm > 0 else "holds at the contact point (press_mm 0)"
        further = (f"; the hand already measured {s_meas:.1f} mm past it, so it is held there, not pulled back"
                   if s_goal > press_mm + 1e-6 else "")
        return (f"{what}: the arm is commanded {s_cmd:.1f} mm past the contact point along the way and "
                f"{side_cmd:.1f} mm sideways of it, the hand turned as planned there (to {_r(goal)}{further}); the "
                f"reference point measures {s_end:.1f} mm past the contact point and {side_end:.1f} mm sideways of it"), hold

    # ── the tools ────────────────────────────────────────────────────────

    def move_palm_path(self, a: dict[str, Any]) -> dict[str, Any]:
        side = a["hand"]
        if self.condition != "multifinger" and _canonical(a).get("shape_on_the_way"):
            return {"ok": False, "error": "shape_on_the_way needs the multifinger condition"}
        if not self.cfg.shape_on_the_way and _canonical(a).get("shape_on_the_way"):
            return {"ok": False, "error": "shape_on_the_way is not available in this run: set the fingers with "
                                          "set_hand_joints or move_fingertip"}
        snap = self.backend.snapshot(with_images=False)
        ub = a.get("until_blocked_mm")
        if ub:
            if not 0.5 <= float(ub) <= 10.0:
                return {"ok": False, "error": "until_blocked_mm must be 0.5..10 (mm per step), or null"}
            if not 0.0 <= float(a.get("press_mm") or 0.0) <= 10.0:
                return {"ok": False, "error": "press_mm must be between 0 and 10 mm or null. Zero and null keep the last command."}
            if _canonical(a).get("shape_on_the_way"):
                return {"ok": False, "error": "until_blocked_mm moves the arm only: change the fingers in another call"}
            saved = self.cfg
            self.cfg = dataclasses.replace(self.cfg, step_m=float(ub) / 1000.0)
            try:
                plan = self.plan_palm(side, a, snap)
            finally:
                self.cfg = saved
        else:
            plan = self.plan_palm(side, a, snap)
        if not plan.get("ok"):
            return {**plan, **({"dry_run": True, "would_be_refused": True} if a.get("dry_run") and plan.get("stop") else {})}
        if ub:
            return self.run_until_blocked(side, plan, a, float(ub) / 1000.0)
        rep = self.run_paths({side: plan}, a, "move_palm")
        per = rep.pop("per_hand", {}).get(side, {})
        return {"ok": rep.pop("ok"), "hand": side, **rep, **per}

    def move_both(self, a: dict[str, Any]) -> dict[str, Any]:
        if self.condition != "multifinger" and any(_canonical(a[s]).get("shape_on_the_way") for s in ("left", "right")):
            return {"ok": False, "error": "shape_on_the_way needs the multifinger condition"}
        if not self.cfg.shape_on_the_way and any(_canonical(a[s]).get("shape_on_the_way") for s in ("left", "right")):
            return {"ok": False, "error": "shape_on_the_way is not available in this run: set the fingers with "
                                          "set_hand_joints or move_fingertip"}
        if not (getattr(self.backend, "step_mode", "") == "joint" and hasattr(self.backend, "step_path")):
            return {"ok": False, "error": "move_both needs the joint layout"}
        snap = self.backend.snapshot(with_images=False)
        plans = {}
        for side in ("left", "right"):
            if (a[side].get("rotate_frame") or "base") not in ("base", "hand"):
                return {"ok": False, "error": f"{side}: rotate_frame must be base or hand"}
            if (a[side].get("reference_offset_frame") or "hand") not in ("base", "hand"):
                return {"ok": False, "error": f"{side}: reference_offset_frame must be hand or base"}
            p = self.plan_palm(side, self.hand_rotations_to_base(
                side, {**a[side], "hand": side, "allow_arm_swing": a.get("allow_arm_swing")}, snap), snap)
            if not p.get("ok"):
                return {**p, "hand": side, "detail": f"{side}: {p.get('detail') or p.get('error')}",
                        **({"dry_run": True, "would_be_refused": True} if a.get("dry_run") else {})}
            plans[side] = p
        rep = self.run_paths(plans, a, "move_both")
        per = rep.pop("per_hand", {})
        return {**rep, "left": per.get("left", {}), "right": per.get("right", {})}


def _point_segment(p, a, b) -> float:
    """Distance from point p to the segment a-b."""
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + ab * t)))


def _shape_words(t: dict) -> str:
    v = "" if t.get("value") is None else f" {t['value']:g}"
    r = t.get("route")
    warn = (f"; no finger route without fingers touching each other ({r.route}; {r.clearance_m * 1000:.1f} mm)"
            if r is not None and not getattr(r, "ok", True) else "")
    return f"{t['posture']}{v}" + (f" ({t['size_note']})" if t.get("size_note") else "") + " (fingers change along the way)" + warn
