"""Joint-space backend operations for the dual-arm MuJoCo example."""
import math

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from we_robot.body import _fk, part_name, predict_arm, wrist_max_roll
from .base import SIDES, StepOutcome


def arm_slice(side):
    return slice(0, 7) if side == "left" else slice(7, 14)


class SimJoints:
    step_mode = "joint"

    def configure_planning(self, settings):
        from we_robot.planning import validate_planning
        validate_planning(settings)
        self.ik_null_gain = settings["ik_null_gain"]
        self.ik_rest_gain = settings["ik_rest_gain"]
        self.max_path_seg_deg = settings["max_path_seg_deg"]
        self.rest_deg = settings["rest_deg"]
        self.rest_weights = settings["rest_weights"]

    def arm_now(self):
        return np.concatenate([self.arm_joints(s) for s in SIDES])

    def arm_joints(self, side):
        return self.d.qpos[self.arms[side]].copy()

    def arm_command_now(self, side):
        return self.command[self.arms[side]].copy()

    def hand_command_deg(self, side):
        return np.degrees(self.command[self.fingers[side]])

    def arm_joint_limits_deg(self, side):
        return np.degrees(self._limits_rad(side))

    def _limits_rad(self, side):
        limits = self.embodiment["arms"]["joint_limits_deg"]
        margin = np.asarray(limits["planning_margin_deg"])
        low = limits[side]["lower"] + margin
        high = limits[side]["upper"] - margin
        high[3] = min(high[3], limits["elbow_j4_max_deg"])
        return np.radians([low, high])

    def wrist_envelope(self):
        cfg = self.embodiment["arms"]["wrist_envelope_deg"]
        return np.radians(cfg["breakpoints"]), np.radians(cfg["planning_margin_deg"])

    def ik_rest(self, side):
        if self.ik_rest_gain <= 0:
            return None
        return np.radians(self.rest_deg[side]), self.rest_weights, self.ik_rest_gain

    def near_joint_limits(self, side, margin_deg=10.):
        lo, hi = self.arm_joint_limits_deg(side)
        current = np.degrees(self.arm_joints(side))
        warnings = [f"J{k+1} at {value:.1f} deg (limits {lo[k]:.0f}..{hi[k]:.0f})"
                    for k, value in enumerate(current)
                    if min(hi[k] - value, value - lo[k]) < margin_deg]
        wrist, margin = self.wrist_envelope()
        cap = np.degrees(wrist_max_roll(wrist, np.radians(current[5])) - margin)
        if abs(current[6]) > cap - margin_deg:
            warnings.append(f"the wrist pair at J6 {current[5]:.1f} / J7 {current[6]:.1f} deg "
                            f"(the coupled wrist allows |J7| up to {cap:.0f} at this J6; bending J6 further lowers it)")
        return warnings

    def limit_hints(self, side, q14=None):
        """Report directions that further load a joint close to its limit."""
        q = self.arm_now() if q14 is None else np.asarray(q14)
        lo, hi = self.arm_joint_limits_deg(side)
        sl = arm_slice(side)
        current = np.degrees(q[sl])
        close = np.flatnonzero(np.minimum(hi-current, current-lo) < 10)
        if not len(close):
            return []
        hints = {j: ([], []) for j in close}
        for axis, sign in zip("xxyyzz", (1,-1)*3):
            delta = np.eye(3)["xyz".index(axis)] * sign
            for k, (move, turn) in enumerate(((np.zeros(3), delta*5), (delta*.02, np.zeros(3)))):
                after = predict_arm(self.kin, side, q, move, turn)
                change = np.degrees(after[sl] - q[sl])
                for j in close:
                    if change[j] * (1 if current[j] > (hi[j]+lo[j])/2 else -1) > .3:
                        hints[j][k].append(("+" if sign > 0 else "-") + axis)
        lines = []
        for j, (turns, moves) in hints.items():
            limit = hi[j] if current[j] > (lo[j]+hi[j])/2 else lo[j]
            lines.append(f"J{j+1} at {current[j]:.1f} deg (limit {limit:.0f}) goes further with "
                         f"rotate_deg about {'/'.join(turns) or 'none'} and moving {'/'.join(moves) or 'none'}; "
                         "the other directions free it")
        return lines

    def tcp_of(self, side, q14):
        return _fk(self.kin, side, q14)

    def tcp_from_joints(self, side, q7):
        q = self.arm_now()
        q[arm_slice(side)] = q7
        return self.tcp_of(side, q)

    def arm_path_to(self, side, dps, rvs_deg, q14=None, limit=64):
        """Accumulate goals in the base frame and subdivide large joint changes."""
        q = self.arm_now() if q14 is None else np.asarray(q14, float).copy()
        sl = arm_slice(side)
        path = []

        def solve(start, dp, rv, depth=0):
            end = predict_arm(self.kin, side, start, dp, rv, limits=self._limits_rad(side),
                              null_gain=self.ik_null_gain, wrist=self.wrist_envelope(), rest=self.ik_rest(side))
            if depth < 4 and np.max(np.abs(end[sl]-start[sl])) > np.radians(self.max_path_seg_deg):
                mid = solve(start, dp/2, rv/2, depth+1)
                return solve(mid, dp/2, rv/2, depth+1)
            path.append(end[sl].copy())
            return end

        goal, orientation = self.tcp_of(side, q)
        for dp, rv in zip(dps, rvs_deg, strict=True):
            goal = goal + dp
            orientation = Rotation.from_rotvec(np.radians(rv)) * orientation
            p, r = self.tcp_of(side, q)
            q = solve(q, goal-p, np.degrees((orientation*r.inv()).as_rotvec()))
        return path[:limit]

    def _hands(self):
        return {s: self.d.qpos[self.fingers[s]].copy() for s in SIDES}

    def finger_over_table(self, side, hands_deg):
        arms = {s: self.arm_joints(s) for s in SIDES}
        hands = self._hands()
        heights = []
        for goal in hands_deg:
            hands[side] = np.radians(goal)
            link, z = self.body.lowest(arms, hands)[side]["finger"]
            heights.append((part_name(link), z-self.table_z))
        return heights

    def _positions(self, q, hands):
        if np.shape(q) != (14,) or any(np.shape(hands[s]) != (20,) for s in SIDES):
            raise ValueError("invalid joint dimensions")
        pos = self.d.qpos.copy()
        for s in SIDES:
            pos[self.arms[s]] = q[arm_slice(s)]
            pos[self.fingers[s]] = hands[s]
        return pos

    def _rows(self, arms, hands, q14=None):
        if not (set(arms) | set(hands)) <= set(SIDES):
            raise ValueError("unknown side")
        lengths = {len(path) for path in (*arms.values(), *hands.values())}
        if len(lengths) != 1 or 0 in lengths:
            raise ValueError("paths need equal, nonzero lengths")
        q = self.arm_now() if q14 is None else np.asarray(q14, float).copy()
        h = self._hands()
        rows = [(q.copy(), h.copy())]
        for i in range(lengths.pop()):
            for side, path in arms.items():
                if np.shape(path[i]) != (7,):
                    raise ValueError("expected seven arm angles")
                q[arm_slice(side)] = path[i]
            for side, path in hands.items():
                h[side] = np.radians(path[i])
            rows.append((q.copy(), h.copy()))
        return rows

    def _samples(self, a, b):
        # Bound joint increments and sample the straight interpolation used in execution.
        count = max(1, math.ceil(np.max(abs(b-a)) / .008))
        for k in range(1, count+1):
            yield a + (b-a)*(k/count)

    def check_path(self, rows):
        """Validate a complete path before committing any simulated motion."""
        lo, hi = self.m.jnt_range.T
        trial = self.trial
        bounds = {s:self._limits_rad(s) for s in SIDES}
        wrist, margin = self.wrist_envelope()
        previous = None
        for k, row in enumerate(rows):
            goal = self._positions(*row)
            suffix = f" (at {k} of {len(rows)-1} along the way)"
            if not np.all(np.isfinite(goal)) or np.any(goal[:54] < lo[:54]-1e-7) or np.any(goal[:54] > hi[:54]+1e-7):
                return "joint limit or nonfinite angle" + suffix
            for side in SIDES:
                q = goal[self.arms[side]]
                lower, upper = bounds[side]
                if np.any(q < lower-1e-7) or np.any(q > upper+1e-7):
                    return f"{side} arm limit" + suffix
                if abs(q[6]) > wrist_max_roll(wrist, q[5])-margin+1e-7:
                    return f"{side} coupled wrist limit" + suffix
            if previous is not None:
                for pose in self._samples(previous, goal):
                    trial.qpos[:] = pose
                    mj.mj_forward(self.m, trial)
                    if any(self._obstacle(c) is None for c in self.blocking_contacts(trial)):
                        return "cross-arm contact" + suffix
                    for s in SIDES:
                        tcp = self._tcp(trial, s)
                        if np.any(tcp < self.envelope["box_min"]) or np.any(tcp > self.envelope["box_max"]):
                            return "TCP outside workspace" + suffix
            previous = goal
        return ""

    def check_arm_path(self, side, qs, q14=None):
        return self.check_path(self._rows({side: qs}, {}, q14))

    def hand_path_problems(self, side, waypoints_deg):
        return self.check_path(self._rows({}, {side: waypoints_deg}))

    def step_arm_path(self, side, qs, note=""):
        return self.step_path({side: qs}, note=note)

    def _obstacle(self, contact):
        for i in contact.geom:
            if self.m.geom_bodyid[i] == 0:
                return int(i)
        return None

    def _stop_detail(self, side, progress):
        # The executor uses these fields for the feedback after a continuous move.
        q = self.arm_command_now(side)
        diff = np.abs(np.degrees(q - self.arm_joints(side)))
        j = int(np.argmax(diff))
        tcp, _ = self.tcp_from_joints(side, q)
        travel = float(np.linalg.norm(tcp - self._tcp(self.d, side))) * 1000
        return {"status_phase": "stopped", "last_stop": {
            "progress": progress, "joint": f"{side} J{j+1}",
            "lag_deg": round(float(diff[j]), 2), "lag_mm": round(travel, 2)}}

    def step_path(self, arm_paths, hand_paths=None, note="", offsets=None):
        """Kinematic playback. Stop at the last free pose and report the first mesh hit."""
        try:
            rows = self._rows(arm_paths, hand_paths or {})
            reason = self.check_path(rows)
        except (ValueError, TypeError) as exc:
            return StepOutcome(False, str(exc))
        if reason:
            return StepOutcome(False, reason)
        for k, row in enumerate(rows[1:]):
            start = self.d.qpos.copy()
            goal = self._positions(*row)
            for side in arm_paths:
                self.command[self.arms[side]] = goal[self.arms[side]]
            for side in hand_paths or {}:
                self.command[self.fingers[side]] = goal[self.fingers[side]]
            samples = list(self._samples(start, goal))
            for i, sample in enumerate(samples):
                prev = self.d.qpos.copy()
                self.d.qpos[:] = sample
                mj.mj_forward(self.m, self.d)
                blockers = self.blocking_contacts(self.d)
                if blockers:
                    c = blockers[0]
                    obstacle = self._obstacle(c)
                    xyz, pair = c.pos.copy(), c.geom.copy()
                    self.keys.update(self, blockers)
                    self.d.qpos[:] = prev
                    mj.mj_forward(self.m, self.d)
                    if obstacle is None:
                        return StepOutcome(True, "cross-arm contact", safety_stop=True)
                    link = self.m.body(self.m.geom_bodyid[next(g for g in pair if g != obstacle)]).name
                    side = "left" if link.startswith("l_") or link.endswith("_L") else "right"
                    event = dict(side=side, link=link, surface=self.m.geom(obstacle).name, xyz=xyz.tolist())
                    event["frame"] = len(self.trajectory)
                    self.touches.append(event)
                    self.trajectory.extend([prev] * 20)
                    progress = (k+i/len(samples))/(len(rows)-1)
                    return StepOutcome(True, detail=self._stop_detail(side, progress))
                self.keys.update(self)
                self.d.time += .01
                self.trajectory.append(sample)
        return StepOutcome(True, detail={"last_stop": None})

    def step_arm_joints(self, side, q7_rad, joints_deg=None, note=""):
        hands = None if joints_deg is None else {side: [joints_deg]}
        return self.step_path({side: [q7_rad]}, hands, note)

    def step_hand(self, side, joints_deg, note=""):
        return self.step_hands({side: joints_deg}, note)

    def step_hands(self, targets, note=""):
        return self.step_path({}, {s: [j] for s, j in targets.items()}, note)

    def step_arm(self, side, dp, rot_deg, note=""):
        return self.step_arm_hand(side, dp, rot_deg, None, note)

    def step_arm_hand(self, side, dp, rot_deg, joints_deg, note=""):
        if side not in SIDES:
            return StepOutcome(False, "unknown side")
        for value, maximum in ((dp, self.max_step_m), (rot_deg, self.max_step_deg)):
            if np.shape(value) != (3,) or not np.isfinite(value).all() or np.linalg.norm(value) > maximum+1e-9:
                return StepOutcome(False, "invalid step")
        path = self.arm_path_to(side, [dp], [rot_deg])
        hands = None
        if joints_deg is not None:
            if np.shape(joints_deg) != (20,):
                return StepOutcome(False, "expected twenty hand angles")
            hands = {side: np.linspace(self.hand_command_deg(side), joints_deg, len(path)+1)[1:]}
        return self.step_path({side: path}, hands, note)

    def hold_at(self, side, q7_rad, offset=None, note=""):
        return self.step_arm_joints(side, q7_rad, note=note)

    def hold_where_it_is(self, side, note=""):
        self.command[self.arms[side]] = self.arm_joints(side)
        return StepOutcome(True)

    def press_after_stop(self, side, offset=None):
        p, _ = self.tcp_from_joints(side, self.arm_command_now(side))
        actual, _ = self.tcp_from_joints(side, self.arm_joints(side))
        delta = np.round((p-actual)*1000, 2).tolist()
        return {"press_mm": delta, "words": f"TCP command minus measured position in mm: {delta}"}
