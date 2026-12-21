"""Tool execution: a validated tool call -> small backend steps -> a report.

All models share the same rules for splitting moves into steps, detecting stalls and holding a grasp. Each
tool returns a structured report. `render()` formats it for the model, which decides how to respond to a
refused step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from we_harness import geometry as g
from we_harness.ablation import calibration_off, depth_off, target_words
from we_harness.backends.base import Backend, Snapshot
from we_harness.paths import PathTools
from we_harness.scene import HeightMap
from we_harness.scene_tools import SceneTools
from we_harness.types import ToolCall, ToolResult


FINGER_SHORT = {"thumb": "thumb", "index_finger": "index", "middle_finger": "middle", "ring_finger": "ring", "pinky": "little"}


@dataclass
class ActionConfig:
    # Disable this to require separate finger commands during palm moves.
    shape_on_the_way: bool = True
    step_m: float = 0.025              # straight-line step (<= backend.max_step_m)
    step_deg: float = 8.0
    max_steps: int = 40                # per tool call
    stall_mm: float = 4.0              # stop_on_contact: arm lags its command by more than this
    arrive_tolerance_mm: float = 6.0   # move_palm's reference point ending farther than this from its target did not arrive
    max_squeeze_mm: float = 15.0       # Cap extra closing travel to reduce sustained motor load.
    trajectory: str = "steps"          # "continuous" (joint mode): a move_palm is ONE smooth motion through its IK
                                       # waypoints, the step service stopping it where the arm stalls; "steps": one
                                       # step at a time with a pause and a check between
    limit_classify_deg: float = 15.0   # a stop with an arm joint this close to its limit is reported as the limit, not
                                       # contact. This margin only classifies an existing stop.
    close_steps: int = 8               # closing increments for closure postures (0..1)
    close_step_mm: float = 4.0         # aperture / diameter postures: closing increment (fixed size, so a short
                                       # close still has steps large enough to tell a stop from free closing)
    max_close_steps: int = 25
    stopped_short_mm: float = 12.0     # no stop seen but the fingers end this far wider than commanded: treated
                                       # as contact (free-closing lag can span several millimetres)
    contact_progress_mm: float = 1.5   # a step that closes less than this while the command closed more than
    contact_command_mm: float = 3.0    # ... this counts as the fingers having stopped (contact)
    contact_confirm_steps: int = 2     # a stop counts only when this many steps in a
                                       # row stopped because free closing can include a slow step.
                                       # contact_at is the first stopped step, the hand holds the confirming step's command
    contact_last_step_gap_mm: float = 3.0  # a stop on the very last step (nothing left to confirm with) counts only
                                           # when the fingers are this much wider than commanded
    # No second closing after contact: the hand keeps the command of the step at which
    # it stopped (>= contact_command_mm inside the measured opening). Actual grip strength depends on the hardware.
    aperture_unit: float = 0.8         # Convert fingertip travel thresholds to contact opening (mm per mm).
    stall_ratio: float = 0.4           # diameter/closure postures: the fingers stopped when the joints moved less
    stall_min_command_deg: float = 3.0  # ... than this share of a commanded step of at least this many degrees
    power_preshape_mm: float = 30.0    # set_hand_shape with a diameter D: fingers open to D + this when the library gives
                                       # the posture no preshape_mm of its own; close_hand then wraps to D
    keep_reference: bool = False       # postures change in place (wrist still). True = registered
                                       # variant: the arm moves so the new posture's reference lands where the old one was
    shape_step_deg: float = 20.0       # set_hand_shape with arm compensation: finger travel per combined step
    direct_step_deg: float = 10.0      # set_hand_joints / move_fingertip: finger travel per step, each step watched for a
                                       # finger that stops following
    direct_stop_min_command_deg: float = 4.0  # a finger "stopped" in a step: commanded at least this, moved < stall_ratio
    direct_stop_lag_deg: float = 4.0          # of it, and now this far behind its command
    shape_tip_floor_m: float | None = None     # pre-check floors for a shape change; None = the station envelope's
    shape_camera_floor_m: float | None = None  # tip_floor_m / housing_floor_m (one source with the gate)
    refuse_finger_contact: bool = False  # Report finger proximity by default.
                                         # Meshes can come within 2 mm of each other at rest.
    blocked_gap_deg: float = 6.0       # fingers_before_after: a finger this far off its command is said to be held back
                                       # (the glove's tension alone leaves 2-3 deg)
    until_blocked_ratio: float = 0.5   # move_palm until_blocked_mm: a step whose measured progress along the way is less
                                       # than this share of the commanded distance is a candidate for contact.
    max_off_line_m: float = 0.03       # a planned path whose reference point leaves its straight way by more than this
                                       # (the arm changing posture on the way) needs allow_arm_swing
    max_waypoint_deg: float = 20.0     # the step service's per-waypoint joint limit (backend max_step_deg):
                                       # Check planned waypoints against the backend limit.
    stage_lifts_m: tuple = (0.05, 0.10, 0.0)  # straight path out of reach: staged paths tried (lift, turn, move over, descend)
    plateau_mm: float = 0.5            # close_hand: the measured opening changing less than this over the last two steps,
                                       # while it stands more than a closing step wider than commanded, is all fingers
                                       # stopped, even if individual fingers still move slightly.
    plateau_share: float = 0.15        # wraps / closure: the same with the measured posture value, this share of a step
    # A compliant object can slow a finger gradually. Check for growing lag in the main flexion joints (thumb cmc_flex, mcp, ip and finger mcp_flex, pip, dip) over contact_confirm_steps. Require contact_lag_deg, a step increase of contact_lag_grow_deg and less than contact_follow_share of the commanded travel. Glove tension alone can cause a steady lag of 2–3 degrees, or 5–8 degrees at the thumb.
    contact_lag_deg: float = 6.0
    thumb_stage_step: float = 0.05     # hook thumb stage after the fingers stopped: closure per thumb step
    contact_lag_grow_deg: float = 0.5   # (wraps command 1-3 deg a step: a finger creeping at half of it grows ~1 deg)
    contact_follow_share: float = 0.7
    contact_lag_min_command_deg: float = 1.0  # a step commanding a finger less than this does not judge it (no change)
    contact_idle_deg: float = 1.0      # postures with more than two closing fingers: a finger whose measured joints moved
                                       # less than this in each of the last two steps counts with the stopped fingers
    hook_hold_lead_deg: float = 8.0    # Ease excess joint lead to reduce sustained load after closing.
    hook_hold_no_open_deg: float = 1.0  # ... the eased command stays at least this close to past the measured joints

    @property
    def contact_window(self) -> str:
        n = self.contact_confirm_steps
        return "1 step" if n == 1 else f"{n} consecutive steps"

    @property
    def probe_rule(self) -> str:
        # Arm probes use a fixed two-step check, independent of finger contact confirmation.
        return (f"An increment counts as slow when the hand travels less than {100 * self.until_blocked_ratio:g}% "
                "of the commanded distance. The probe stops after two consecutive slow steps or a controller stall.")

    def prompt_fields(self) -> dict:
        """Values shared by the system prompt and tool descriptions, in user-facing units."""
        return {
            "max_off_line_cm": 100 * self.max_off_line_m,
            "probe_rule": self.probe_rule,
            "shape_motion": ("The wrist can move to keep the reference point in place as the fingers change shape."
                             if self.keep_reference else
                             "The wrist stays still, so the reference point can shift as the fingers change shape."),
            "finger_route_rule": ("The precheck rejects the change if it finds no route without finger contact."
                                  if self.refuse_finger_contact else
                                  "The precheck warns if it finds no route without finger contact."),
            "contact_window": self.contact_window,
            "contact_lag_deg": self.contact_lag_deg,
            "contact_follow_percent": 100 * self.contact_follow_share,
            "stall_percent": 100 * self.stall_ratio,
            "thumb_stage_step": self.thumb_stage_step,
            "hook_hold_lead_deg": self.hook_hold_lead_deg,
            "max_squeeze_mm": self.max_squeeze_mm,
        }


def _with_outcome(name: str, rep: dict) -> dict:
    """Put the motion outcome next to `ok` so the model sees when an accepted motion stops short."""
    if not rep.get("ok", True) and rep.get("stop") in (None, "refused"):
        return rep                                          # a refusal says so in its own words
    stop, det = rep.get("stop"), (rep.get("detail") or "").strip()
    err = rep.get("error_mm") if rep.get("error_mm") is not None else rep.get("tip_error_mm")
    if name == "move_fingertip":
        if err is None or err <= 3.0:
            return rep
        words = f"NOT at the goal: the {rep.get('point', 'point')} ended {err:.0f} mm from it"
    elif stop == "arrived":
        return rep
    elif stop == "blocked":
        words = f"stopped where something held the hand ({det})" if det else "stopped where something held the hand"
    elif stop in ("stopped_on_contact", "stopped_at_joint_limit", "ended_short"):
        words = f"NOT at the target ({stop}): {det}" + (f"; {err:.0f} mm from it" if err is not None else "")
    elif stop == "safety_stop":
        words = f"SAFETY STOP: {det}"
    else:
        return rep
    out = {"ok": rep.get("ok", True), "outcome": words}
    out.update({k: v for k, v in rep.items() if k != "ok"})
    return out

@dataclass
class ActionState:
    points: dict[str, np.ndarray] = field(default_factory=dict)   # located points
    posture: dict[str, tuple[str, float | None]] = field(default_factory=dict)  # last commanded per hand
    object_diameter: dict[str, float] = field(default_factory=dict)  # power: the diameter the model gave
    # Only reuse an object diameter with the posture for which it was supplied.
    object_diameter_posture: dict[str, str] = field(default_factory=dict)
    # a hook's thumb stage: per hand (posture, the hooking fingers' value, the thumb's value) when
    # close_hand ran the thumb on past the fingers; the hand's command is then the posture at the fingers' value with
    # the thumb at its own value (state.posture keeps the fingers' value)
    thumb_stage: dict[str, tuple[str, float, float]] = field(default_factory=dict)
    safety_stopped: bool = False
    # per hand, the posture command it held before its fingers were set directly (set_hand_joints / move_fingertip):
    # close_hand starts from it instead of the posture's widest value
    before_direct: dict[str, tuple[str, float | None]] = field(default_factory=dict)
    # per hand, the target of its last move_palm that arrived (a relative `by` builds on it)
    last_target: dict[str, dict] = field(default_factory=dict)
    # measured objects: id -> {name, centre, extents_m, upright, points, measured_at,
    # motions_at, reliable}; names -> id
    objects: dict[int, dict] = field(default_factory=dict)
    names: dict[str, int] = field(default_factory=dict)
    next_id: int = 1
    motions: int = 0                                     # motions executed so far (the object table says how many since)
    pending_recall: list = field(default_factory=list)   # earlier images to attach to the next observation


FINGERS = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")


#: Postures whose grasp reference is the midpoint of their contact points: every `aperture_mm` posture of the library
#: with a `contacts` entry. Not a fixed list: the executor asks
#: the library (`is_contact_posture`; `Executor.PAD_PINCHES` is filled from the library it loads).
PAD_PINCHES: tuple[str, ...] = ()
#: per-posture axes from the library's contact_axes, offered to orient after the library `axes`; the library's
#: own list when it has one
CONTACT_AXES = ("contact_finger_direction", "contact_face_normal")


def _contact_axis_names() -> tuple[str, ...]:
    try:
        from we_robot.hands.library import Posture

        return tuple(getattr(Posture, "CONTACT_VECTORS", CONTACT_AXES))
    except Exception:  # noqa: BLE001
        return CONTACT_AXES


def _r(x, n: int = 3) -> list[float]:
    return [round(float(v), n) for v in x]


class Executor(SceneTools, PathTools):

    def _finger_checker(self, side):
        from we_robot.hands.collision import checker
        factory = getattr(self.backend, "finger_collision_checker", checker)
        col = factory(side)
        if not all(callable(getattr(col, k, None)) for k in ("clearance", "path_clearance")):
            raise TypeError("Invalid finger collision checker")
        return col

    def __init__(self, backend: Backend, *, condition: str, config: ActionConfig | None = None,
                 ablation: str | None = None):
        from we_robot.hands.gripper import Gripper
        from we_robot.hands.library import PostureLibrary

        self.backend = backend
        self.condition = condition
        # a registered ablation (we_harness/ablation.py): what the model is shown and may call
        self.ablation = ablation
        self.cfg = config or ActionConfig()
        self._pinch_ref_cache: dict = {}
        env = getattr(backend, "envelope", None) or {}
        if self.cfg.shape_tip_floor_m is None or self.cfg.shape_camera_floor_m is None:
            from dataclasses import replace

            # Use the reference limits when a test backend has no envelope.
            self.cfg = replace(self.cfg,
                               shape_tip_floor_m=self.cfg.shape_tip_floor_m if self.cfg.shape_tip_floor_m is not None
                               else float(env.get("tip_floor_m", -0.015)),
                               shape_camera_floor_m=self.cfg.shape_camera_floor_m if self.cfg.shape_camera_floor_m is not None
                               else float(env.get("housing_floor_m", 0.015)))
        self.library = PostureLibrary.load()
        self.PAD_PINCHES = tuple(n for n in self.library.names() if self.is_contact_posture(n))
        self.gripper = Gripper(self.library)
        if condition == "gripper":
            # the gripper's posture (pinch_pad, hidden from the model's posture list) runs through the
            # same shape and close code; this condition offers no posture tool, so nothing else can name it
            self.library.hidden = self.library.hidden - {self.gripper.posture.name}
        self.state = ActionState()
        self.frames: dict[int, list] = {}      # decision -> the images it observed (filled by the loop)
        self.decision = 0                      # the decision being executed (set by the loop)
        # the head camera's view of the work area: only backends with depth have one
        self.hm = HeightMap.for_envelope(env) if hasattr(backend, "ego_depth") else None
        if depth_off(ablation):     # no height map, no clearance report, no measured objects (depth is still recorded)
            self.hm = None
        self.scene_note = ""

    # ── dispatch ──────────────────────────────────────────────────────────

    # ── posture and reference bookkeeping ────────────────────────────────

    def posture_now(self, side: str, snap: Snapshot) -> tuple[tuple[str, float | None] | None, str]:
        """The hand's posture: the last one commanded, else the library posture
        the measured joints are in (within 8 deg), else unknown."""
        p = self.state.posture.get(side)
        if p:
            tv = self.stage_thumb_value(side, p[0], p[1])
            return p, ("commanded" if tv is None else
                       f"commanded; the hooking fingers at {p[1]:g}, the thumb on in its stage at {tv:g}")
        cands = self.library.infer_candidates(side, snap.hand_deg[side])
        if not cands:
            return None, "not a library posture"
        how = "inferred from the joints"
        if len(cands) > 1:     # some postures share shapes at the ends of their ranges
            how += " (also within 8 deg of " + ", ".join(
                f"{n}{'' if v is None else f' {v:g}'}" for _, n, v in cands[1:3]) + ")"
        return (cands[0][1], cands[0][2]), how

    def stage_thumb_value(self, side: str, posture: str, value: float | None) -> float | None:
        """The thumb's value when close_hand ran a hook's thumb stage on past the hooking fingers' value `value`
        (state.thumb_stage), else None."""
        r = self.state.thumb_stage.get(side)
        if r is None or value is None or r[0] != posture or abs(float(r[1]) - float(value)) > 1e-6:
            return None
        return float(r[2])

    def posture_joints(self, side: str, posture: str, value: float | None) -> np.ndarray:
        """Return the commanded joints in degrees, including the thumb position held after a hook's thumb
        stage."""
        q = np.asarray(self.library.joints_deg(side, posture, value), float).copy()
        tv = self.stage_thumb_value(side, posture, value)
        if tv is not None:
            q[:4] = np.asarray(self.library.joints_deg(side, posture, tv), float)[:4]
        return q

    def is_contact_posture(self, name: str | None) -> bool:
        """A posture keyed by its contact opening, with contact points (pinch_side, pinch_pad, lateral,
        tripod, quadpod, palmar)."""
        try:
            p = self.library.get(name)
        except Exception:  # noqa: BLE001 - unknown name: not one
            return False
        return p.param == "aperture_mm" and bool(p.contacts)

    def contact_fingers(self, name: str) -> tuple[str, ...]:
        """The fingers whose contact points the posture defines (thumb first), else the fingers it closes."""
        p = self.library.get(name)
        if p.contacts:
            return tuple(f for f in FINGERS if f in p.contacts)
        return tuple(p.fingers) or FINGERS

    def contacts_on(self, side: str, name: str, q_deg) -> dict[str, Any]:
        """The posture's contact points, reference (their midpoint), grasp axis and opening for these joints, on
        the hand model (we_robot.hands.contacts; the sign of the axis as the library's)."""
        from we_robot.hands.contacts import posture_contacts

        p = self.library.get(name)
        hint = next(iter(((p.axes or {}).get(side) or {}).values()), None)
        return posture_contacts(g._hand(side), np.radians(np.asarray(q_deg, float)), p.contacts, hint)

    def opening_mm(self, side: str, name: str, q_deg) -> float:
        """A contact posture's opening (mm) for these joints: free space between its contact surfaces along the
        grasp axis on the hand model (< 0: the surfaces press into each other)."""
        return float(self.contacts_on(side, name, q_deg)["opening_mm"])

    def _posture_contacts(self, side: str, post) -> dict[str, Any]:
        """contacts_on at the posture's own joints for its value (cached)."""
        key = (side, post[0], None if post[1] is None else round(float(post[1]), 1))
        if key not in self._pinch_ref_cache:
            self._pinch_ref_cache[key] = self.contacts_on(side, post[0], self.library.joints_deg(side, post[0], post[1]))
        return self._pinch_ref_cache[key]

    def _pinch_contacts(self, side: str, post) -> tuple[np.ndarray, np.ndarray]:
        """(midpoint, unit grasp axis) in the hand frame for a contact posture at its commanded opening: the
        midpoint of the thumb's contact point and the opposing contact points' centroid, each on its phalanx
        axis. Use the line through the two contacts with the sign of the library axis."""
        c = self._posture_contacts(side, post)
        return np.asarray(c["mid"], float), np.asarray(c["axis"], float)

    def posture_axes_hand(self, side: str, post) -> dict[str, np.ndarray]:
        """The posture's own axes in the hand frame (contact postures: the real contact line at this opening and,
        with three or more contact fingers, the row of the opposing contact points)."""
        if post is None:
            return {}
        axes = {k: np.asarray(v, float) for k, v in ((self.library.get(post[0]).axes or {}).get(side) or {}).items()}
        if self.is_contact_posture(post[0]) and axes:
            c = self._posture_contacts(side, post)
            axes[next(iter(axes))] = np.asarray(c["axis"], float)
            opp = [f for f in self.contact_fingers(post[0]) if f != "thumb"]
            if "finger_row" in axes and len(opp) >= 2:
                row = np.asarray(c["points"][opp[-1]], float) - np.asarray(c["points"][opp[0]], float)
                if np.linalg.norm(row) > 1e-6:
                    axes["finger_row"] = row / np.linalg.norm(row)
        # the way the contact fingers point and the mean normal of the
        # opposed contact faces at this opening can differ from the hand axes.
        ca = self.library.get(post[0]).contact_axes(side, post[1])
        for k in _contact_axis_names():
            if ca and ca.get(k) is not None and axes:
                axes[k] = np.asarray(ca[k], float)
        return axes

    def reference_hand(self, side: str, choice: str | None, snap: Snapshot) -> tuple[np.ndarray, str]:
        """(point in the hand frame, label) for a `move_palm` reference choice (canonical: geometry.reference_spec)."""
        base, off = g.split_offset(choice or "posture")
        if off is not None:
            p, label = self.reference_hand(side, base, snap)
            return p + g.hand_axes_matrix(side) @ off, g.reference_label(f"{label}|offset:" + ",".join(g._num(x) for x in off))
        base, at = g.split_at(choice or "posture")
        if at is not None:
            if base != "posture":
                raise ValueError(f"reference_at needs reference posture, not `{base}`")
            return self.posture_reference_at(side, self.posture_now(side, snap)[0], at)
        if choice in (None, "posture"):
            post, _ = self.posture_now(side, snap)
            if post is not None and self.is_contact_posture(post[0]):
                # Where the object sits with collinear contact forces: a pinch aimed with the
                # fingertip midpoint held a corn by the tips and it slipped; pinch_side presses the thumb PAD against the
                # SIDE of the index finger, pinch_pad the index pad against the thumb. The midpoint of the thumb's
                # contact point and the opposing ones' centroid, at this posture's commanded opening (library v2:
                # every contact posture).
                return self._pinch_contacts(side, post)[0], f"{post[0]} reference (between the contact points)"
            if post is not None:
                p = self.library.get(post[0])
                if p.reference:
                    return self.posture_ref(side, post[0], self.reference_value_now(side, post))
            return g.named_point_hand(side, "tip_midpoint", snap.hand_deg[side]), "tip_midpoint (no library posture known)"
        if choice in ("approach", "press"):
            # a posture's extra reference (library extra_references): approach = open's stand-off point; press = point's
            # pressing point on the index fingertip, between its pad and its very end
            owner = {"approach": "open", "press": "point"}[choice]
            post, _ = self.posture_now(side, snap)
            if post is None:
                raise ValueError(f"`{choice}` belongs to a posture ({owner}); the hand is not in a library posture")
            label = {"approach": "approach point", "press": "pressing point"}[choice]
            return self.library.get(post[0]).extra_reference_m(side, choice), f"{post[0]} {label}"
        if choice == "tcp":
            o, r = g.hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
            return r.T @ (snap.tcp_p[side] - o), "tcp (wrist flange point)"
        return g.named_point_hand(side, choice, snap.hand_deg[side]), g.reference_label(choice)

    def posture_reference_at(self, side: str, post, value: float) -> tuple[np.ndarray, str]:
        """(hand-frame point, label): the posture's reference point as it will be once the posture is at `value` (move_palm
        `reference_at`), the hand's shape unchanged: contact postures the contact midpoint at
        that opening, diameter postures and hooks the library's reference for that diameter / closure, all on the hand
        model with the library's joints for that value (as the reference at the commanded value is). ValueError (with
        the posture's range) when there is no posture with a parameter or the value is outside its range."""
        if post is None:
            raise ValueError("reference_at needs the hand in a library posture (set_hand_shape first, or "
                             "shape_on_the_way); the hand is not in one")
        p = self.library.get(post[0], hidden_ok=True)
        if p.param is None:
            raise ValueError(f"reference_at: {post[0]} has no parameter (its reference point does not change); give "
                             "reference_at null")
        lo, hi = p.range(side)
        v = float(value)
        if not lo - 1e-6 <= v <= hi + 1e-6:
            raise ValueError(f"reference_at {v:g} is outside {post[0]}'s {p.param} range {lo:g}..{hi:g}")
        if self.is_contact_posture(post[0]):
            return (np.asarray(self._posture_contacts(side, (post[0], v))["mid"], float),
                    f"{post[0]} reference (between the contact points) as at {p.param} {v:g}")
        if not p.reference:
            raise ValueError(f"reference_at: {post[0]} has no reference point")
        kind = p.reference_kind.replace("_", " ")
        return np.asarray(p.reference_m(side, v), float), f"{post[0]} reference ({kind}) as at {p.param} {v:g}"

    def reference_by_value(self, side: str, post, min_mm: float = 1.0) -> dict[str, Any] | None:
        """Track how a posture's reference point shifts as it closes. Express the library's reference or
        contact point at each opening relative to the current one, along the hand axes.
        None for a posture without a parameter, or when no value moves it by min_mm."""
        if post is None or post[1] is None:
            return None
        try:
            p = self.library.get(post[0], hidden_ok=True)
            if p.param is None:
                return None
            lo, hi = p.range(side)
            used = self.reference_value_now(side, post)
            ref0 = np.asarray(self.posture_reference_at(side, post, used)[0], float)
            vals = {float(lo), float(hi), float(post[1]), float(used)} | {float(v) for v in np.linspace(lo, hi, 5)[1:-1]}
            if p.thumb_stage_from() is not None:
                vals.add(float(p.thumb_stage_from()))
            nd = 2 if p.param == "closure" else 1
            rows, far = {}, 0.0
            m = g.hand_axes_matrix(side)
            for v in sorted(vals):
                d = (np.asarray(self.posture_reference_at(side, post, v)[0], float) - ref0) * 1000.0
                far = max(far, float(np.linalg.norm(d)))
                rows[f"{v:.{nd}f}"] = {"shift_mm": _r(m @ d, 1), "distance_mm": round(float(np.linalg.norm(d)), 1)}
        except Exception:  # noqa: BLE001 - facts for the report only
            return None
        if far < min_mm:
            return None
        unit = "" if p.param == "closure" else " mm"
        why = ("the object's diameter given to set_hand_shape; the fingers stand preshaped wider"
               if p.reference_by_param and not self.is_contact_posture(post[0]) and abs(used - float(post[1])) > 1e-6
               else "the commanded value")
        return {"posture": post[0], "reference_taken_at": f"{used:.{nd}f}{unit} ({why})",
                "commanded_value": round(float(post[1]), 2), "by_value": rows,
                "note": (f"where {post[0]}'s reference point lies at other values of its "
                         f"{ {'aperture_mm': 'opening', 'diameter_mm': 'diameter'}.get(p.param, p.param)}, "
                         f"relative to the one this move uses (hand model, along thumb side, palm normal, finger "
                         f"direction, mm); the object sits at the reference of the value the hand will close to, so "
                         f"`reference_at` that value aligns that one instead")}

    def reference_value_now(self, side: str, post) -> float | None:
        """The parameter value the posture's reference is taken at without reference_at: the commanded opening / closure,
        or for a diameter posture the object's diameter given for it (the fingers may be preshaped wider)."""
        if post is None or post[1] is None:
            return None
        p = self.library.get(post[0], hidden_ok=True)
        if p.param == "diameter_mm":
            d = self.object_diameter_for(side, post[0])
            return float(post[1] if d is None else d)
        return float(post[1])

    def object_diameter_for(self, side: str, posture: str) -> float | None:
        """The object diameter the model gave for this diameter posture (set_hand_shape / shape_on_the_way / close_hand),
        or None when the one recorded was given for another posture."""
        d = self.state.object_diameter.get(side)
        if d is None:
            return None
        owner = self.state.object_diameter_posture.get(side)
        return float(d) if owner in (None, posture) else None

    def set_object_diameter(self, side: str, posture: str, d: float) -> None:
        self.state.object_diameter[side] = float(d)
        self.state.object_diameter_posture[side] = posture

    def posture_ref(self, side: str, posture: str, value: float | None) -> tuple[np.ndarray, str]:
        """(hand-frame reference point, label) of a library posture at a value of its parameter: contact postures the
        contact midpoint at that opening, diameter postures that of an object of that diameter, hooks that at that
        closure, fixed
        postures their one point."""
        p = self.library.get(posture, hidden_ok=True)
        if self.is_contact_posture(posture) and value is not None:
            return self._pinch_contacts(side, (posture, value))[0], f"{posture} reference (between the contact points)"
        kind = p.reference_kind
        if p.reference_by_param and value is not None:
            if p.param == "diameter_mm":
                return p.reference_m(side, value), f"{posture} reference ({kind} of a {value:g} mm object)"
            return p.reference_m(side, value), f"{posture} reference ({kind} at {p.param} {value:g})"
        return p.reference_m(side), f"{posture} reference ({kind})"

    def _hands_now(self, snap) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
        """(command, measured) hand joints of both hands now, or None when the backend cannot tell."""
        try:
            return {s: (self._hand_command(s, snap), np.asarray(snap.hand_deg[s], float).copy()) for s in ("left", "right")}
        except Exception:  # noqa: BLE001 - facts for the report; never a reason for a tool to fail
            return None

    def _fingers_before_after(self, before, after) -> dict[str, Any]:
        """Per hand and finger, what the tool did to the fingers' command and their measured joints, said the same way
        across motion tools, including the starting state and the difference between commanded and measured
        positions."""
        if before is None or after is None:
            return {}
        out: dict[str, Any] = {}
        for side in ("left", "right"):
            (c0, m0), (c1, m1) = before[side], after[side]
            nm = _joint_names(side)
            lines, closed_in = {}, []
            for fi, f in enumerate(FINGERS):
                sl = range(4 * fi, 4 * fi + 4)
                dc = [j for j in sl if abs(c1[j] - c0[j]) > 0.5]
                dm = [j for j in sl if abs(m1[j] - m0[j]) > 1.0]
                if not dc and not dm:
                    continue
                short = lambda j: nm[j].split("_", 1)[-1]   # noqa: E731 - "index_pip" -> "pip"
                parts = []
                if dc:
                    parts.append("command " + ", ".join(f"{short(j)} {c0[j]:.0f}->{c1[j]:.0f}" for j in dc))
                else:
                    parts.append("command unchanged")
                if dm:
                    parts.append("measured " + ", ".join(f"{short(j)} {m0[j]:.0f}->{m1[j]:.0f}" for j in dm))
                gap = float(np.abs(c1[list(sl)] - m1[list(sl)]).max())
                # Glove tension alone can account for a few degrees of lag.
                parts.append(f"now {gap:.0f} deg from its command" + (
                    " (something holds it back: it keeps pushing toward the command)" if gap > self.cfg.blocked_gap_deg
                    else " (a few degrees off; the glove's tension alone gives up to about 4)" if gap > 3.0 else ""))
                # A finger that catches up to an unchanged command may have lost contact.
                gap0 = float(np.abs(c0[list(sl)] - m0[list(sl)]).max())
                c_same = float(np.abs(c1[list(sl)] - c0[list(sl)]).max()) <= 0.5
                if c_same and gap0 > self.cfg.blocked_gap_deg and gap < 0.5 * gap0 and gap0 - gap >= 3.0:
                    closed_in.append(FINGER_SHORT[f])
                    parts.append(f"it was held {gap0:.0f} deg short of its command before and has closed in to {gap:.0f}: "
                                 f"what held it back is no longer there")
                lines[FINGER_SHORT[f]] = "; ".join(parts)
            if not lines:
                continue
            gap_fn = g._hand(side).gap
            o = [float(gap_fn(np.radians(q)) * 1000) for q in (c0, c1, m0, m1)]
            out[side] = {**lines, "thumb_index_tip_mm": f"command {o[0]:.0f}->{o[1]:.0f}, measured {o[2]:.0f}->{o[3]:.0f}"}
            if closed_in:
                out[side]["held_fingers_closed_in"] = (
                    f"{', '.join(closed_in)} {'was' if len(closed_in) == 1 else 'were'} held back by something and "
                    f"closed in toward the command during this action (thumb-index fingertips {o[2]:.0f} -> {o[3]:.0f} mm "
                    f"measured): what held them back is no longer against them, so what the hand held may have slipped "
                    f"or dropped (or the fingers came off something they pressed on); look before going on")
        warn = [f"{s_}: {v['held_fingers_closed_in']}" for s_, v in out.items() if v.get("held_fingers_closed_in")]
        return ({"fingers_before_after": out, **({"held_object_warning": "; ".join(warn)} if warn else {})}
                if out else {})

    def run(self, call: ToolCall, memo_setter) -> ToolResult:
        from we_harness.ablation import fill_removed

        a = fill_removed(call.name, call.arguments, self.ablation)
        from we_harness.tools import NON_MOVING

        moving = call.name not in NON_MOVING and not a.get("dry_run")
        if moving:
            from we_harness.backends.contract import validate_snapshot

            start = self.backend.snapshot(with_images=False)
            if self.state.safety_stopped or start.faults:
                self.state.safety_stopped = True
                detail = "; ".join(start.faults) or "safety gate latched"
                return ToolResult(call.id, call.name, False, {"ok": False, "stop": "safety_stop", "detail": detail},
                                  f"{call.name}: SAFETY STOP: {detail}")
            validate_snapshot(start, with_images=False)
            before = self._hands_now(start)
        try:
            self._assume = []
            if a.get("assume"):
                self._assume, err = self.parse_assume(a["assume"])
                if err:
                    raise ValueError(err)
            if call.name == "locate":
                rep = self.locate(a)
            elif call.name == "scan_scene":
                rep = self.scan_scene(a)
            elif call.name == "measure_object":
                rep = self.measure_object(a)
            elif call.name == "move_palm":
                rep = self.move_palm(a)
            elif call.name == "move_both":
                rep = self.move_both(a)
            elif call.name == "set_hand_shape":
                rep = self.set_hand_shape(a["hand"], a["posture"], a["value"], None, bool(a.get("dry_run")))
            elif call.name == "close_hand":
                rep = self.close_hand(a["hand"], a["posture"], a["target"], a.get("squeeze_mm"),
                                      a.get("start_from") or "tighter", a.get("thumb"))
            elif call.name == "set_hand_joints":
                kw = {"relative": bool(a.get("relative")), "relative_to": a.get("relative_to") or "command",
                      "stop_at_contact": bool(a.get("stop_at_contact"))}
                if a.get("finger") and a["finger"] != "all":
                    rep = self.set_hand_joints(a["hand"], None, a["finger"], a["joints_deg"], bool(a.get("dry_run")), **kw)
                else:
                    rep = self.set_hand_joints(a["hand"], a["joints_deg"], None, None, bool(a.get("dry_run")), **kw)
            elif call.name == "move_fingertip":
                rep = self.move_fingertips(a["hand"], [{"finger": a["finger"], "point": a.get("point") or "tip",
                                                        "target": a["target"]}, *(a.get("also") or [])],
                                           bool(a.get("relative")), a.get("frame") or "base", bool(a.get("dry_run")),
                                           start_from=a.get("start_from") or "command",
                                           stop_at_contact=bool(a.get("stop_at_contact")))
            elif call.name == "set_arm_joints":
                rep = self.set_arm_joints(a["hand"], a["joints_deg"], bool(a.get("dry_run")), bool(a.get("relative")))
            elif call.name == "gripper":
                rep = self.gripper_tool(a["hand"], a["width_mm"], a["close"])
            elif call.name == "recall":
                rep = self.recall(a["decision"], a["cameras"])
            elif call.name == "posture_sheet":
                rep = self.posture_sheet(a["posture"])
            elif call.name == "note":
                text = memo_setter(a["text"])
                rep = {"ok": True, "memo_chars": len(text)}
            elif call.name == "done":
                return ToolResult(call.id, call.name, True, {"claim": a["claim"]}, "episode ends: done declared", terminal="done")
            elif call.name == "give_up":
                return ToolResult(call.id, call.name, True, {"reason": a["reason"]}, "episode ends: gave up", terminal="give_up")
            else:
                rep = {"ok": False, "error": f"unknown tool {call.name}"}
        except (ValueError, KeyError) as e:
            rep = {"ok": False, "error": str(e)}
        if moving and isinstance(rep, dict):
            end = self.backend.snapshot(with_images=False)
            if end.faults or self.state.safety_stopped:
                self.state.safety_stopped = True
                detail = "; ".join(end.faults) or rep.get("detail") or "safety gate latched"
                rep = {**rep, "ok": False, "stop": "safety_stop", "detail": detail}
            else:
                validate_snapshot(end, with_images=False)
            rep = {**rep, **self._fingers_before_after(before, self._hands_now(end))}
        if isinstance(rep, dict) and call.name in ("move_palm", "move_both", "set_arm_joints", "move_fingertip"):
            rep = _with_outcome(call.name, rep)
        hint = _refusal_hint(rep, self.ablation)
        if hint:
            rep = {**rep, "hint": hint}
        return ToolResult(call.id, call.name, bool(rep.get("ok")), rep, render(call.name, rep))

    # ── perception ────────────────────────────────────────────────────────

    def recall(self, decision, cameras) -> dict[str, Any]:
        from we_harness.types import Image

        d = int(decision)
        if d not in self.frames:
            have = f"{min(self.frames)}..{max(self.frames)}" if self.frames else "none yet"
            return {"ok": False, "error": f"no observation for decision {d} (this episode has {have})"}
        imgs = [i for i in self.frames[d] if cameras is None or i.camera in cameras]
        if not imgs:
            return {"ok": False, "error": f"decision {d} has no image from {cameras}; it has {[i.camera for i in self.frames[d]]}"}
        # appended, like the overlays (a recall replaced the overlays and recalls before it)
        self.state.pending_recall = list(self.state.pending_recall) + [
            Image(f"recalled decision {d} {i.camera}", i.jpeg, i.width, i.height) for i in imgs]
        return {"ok": True, "decision": d, "cameras": [i.camera for i in imgs],
                "note": "the images are attached to the next observation"}

    def posture_sheet(self, posture: str) -> dict[str, Any]:
        """Attach a posture reference sheet to the next observation, like a recalled image."""
        from we_harness import HARNESS_ROOT
        from we_harness.types import Image

        try:
            self.library.get(posture)
        except Exception as e:  # noqa: BLE001 - unknown or hidden posture
            return {"ok": False, "error": str(e)}
        path = HARNESS_ROOT / "prompts" / "posture_sheets" / f"posture_{posture}.jpg"
        if not path.is_file():
            return {"ok": False, "error": f"no review sheet for `{posture}` ({path.name} is missing)"}
        jpeg = path.read_bytes()
        try:
            import cv2
            h, w = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape[:2]
        except Exception:  # noqa: BLE001
            w = h = 0
        self.state.pending_recall = list(self.state.pending_recall) + [Image(f"posture sheet {posture}", jpeg, w, h)]
        return {"ok": True, "posture": posture, "note": "the sheet is attached to the next observation"}

    def locate(self, a: dict[str, Any]) -> dict[str, Any]:
        if calibration_off(self.ablation):     # not in this ablation's tool list (no_calibration); refused here too
            return {"ok": False, "error": "unknown tool"}
        snap = self.backend.snapshot(with_images=False)
        cams, pixels = [], []
        for v in a["views"]:
            if v["camera"] not in snap.cameras:
                return {"ok": False, "error": f"no calibration for {v['camera']}"}
            cams.append(snap.cameras[v["camera"]])
            pixels.append(v["pixel"])
        if a.get("plane"):
            return self._locate_on_plane(a["name"], cams, pixels, a["plane"], snap)
        no_depth = depth_off(self.ablation)
        if len(cams) > 3:
            return {"ok": False, "error": "without `plane`, give the same point in 1-3 views (more views: with a plane)"
                    if not no_depth else "without `plane`, give the same point in 2-3 cameras (more views: with a plane)"}
        if len(cams) == 1 and not no_depth:
            return self._locate_depth(a["name"], cams[0], pixels[0], snap)
        if len({c.name for c in cams}) < 2:
            return {"ok": False, "error": "mark the point in two DIFFERENT cameras (or once in ego_camera, which has depth)"
                    if not no_depth else "views: the same point in 2-3 different cameras, or 1-12 pixels with `plane`"}
        t = g.triangulate(cams, pixels)
        if t["ok"]:
            self.state.points[a["name"]] = t["xyz"]
        # both measurements when ego_camera is among the views: the depth under its pixel, and how far the two
        # disagree (give triangulation AND depth; a large gap means different points were marked)
        depth_check = {}
        if any(c.name == "ego_camera" for c in cams) and not no_depth:
            dep = getattr(self.backend, "ego_depth", lambda: None)()
            if dep is not None:
                k = [c.name for c in cams].index("ego_camera")
                pd, n = dep.point_at(cams[k].K, cams[k].distortion, pixels[k])
                if pd is not None:
                    gap = float(np.linalg.norm(pd - t["xyz"]))
                    depth_check = {"depth_xyz": _r(pd), "depth_vs_triangulation_mm": round(gap * 1000, 1)}
                    if gap > 0.01:
                        depth_check["disagreement"] = (
                            f"depth and triangulation are {gap * 100:.1f} cm apart: the views probably mark different "
                            f"physical points, or the ego pixel is on an edge (stored: the triangulated point)")
        return {"ok": bool(t["ok"]), "name": a["name"], "xyz": _r(t["xyz"]), **depth_check,
                "height_over_table_m": round(g.over_table(snap, t["xyz"]), 3),
                "ray_distance_mm": [round(d * 1000, 1) for d in t["ray_distance_m"]],
                "reprojection_px": [None if r is None else round(r, 1) for r in t["reprojection_px"]],
                "stored": bool(t["ok"]),
                **({} if t["ok"] else {"error": "the rays do not agree (different points marked, or behind a camera); not stored"})}

    def _locate_on_plane(self, name, cams, pixels, plane, snap) -> dict[str, Any]:
        """`locate` with `plane`: each marked pixel's view ray meets a
        known plane (any camera, the wrist cameras too); with three or more pixels also the circle through them (a rim,
        an edge) in that plane. Exact only when the marked pixels really show points of that plane."""
        h, pt, nm = plane.get("height_m"), plane.get("point"), plane.get("normal")
        if h is not None and (pt or nm):
            return {"ok": False, "error": "plane: give height_m, or point and normal, not both"}
        if h is not None:
            p0, n = np.array([0.0, 0.0, float(h)]), np.array([0.0, 0.0, 1.0])
            words = f"the horizontal plane z = {float(h):.3f} m ({(float(h) - snap.table_z) * 100:.1f} cm over the table)"
        elif pt is not None and nm is not None and len(pt) == 3 and len(nm) == 3:
            p0, n = np.asarray(pt, float), np.asarray(nm, float)
            if np.linalg.norm(n) < 1e-9:
                return {"ok": False, "error": "plane.normal must not be zero"}
            n = n / np.linalg.norm(n)
            words = f"the plane through {_r(p0)} with normal {_r(n, 3)}"
        else:
            return {"ok": False, "error": "plane: give height_m (a horizontal plane, base-frame z in m), or point "
                                          "[x, y, z] and normal [a, b, c]"}
        dep = None
        rows, pts = [], []
        for cam, px in zip(cams, pixels):
            r = g.pixel_on_plane(cam, px, p0, n)
            row: dict[str, Any] = {"camera": cam.name, "pixel": [round(float(x), 1) for x in px]}
            if not r["ok"]:
                rows.append({**row, "error": r["why"]})
                continue
            pts.append(r["xyz"])
            row.update({"xyz": _r(r["xyz"]), "height_over_table_m": round(g.over_table(snap, r["xyz"]), 3),
                        "range_m": round(r["range_m"], 3), "ray_to_plane_deg": round(r["ray_to_plane_deg"], 1),
                        "mm_per_px": round(r["mm_per_px"], 2), "mm_per_mm_plane_error": round(r["mm_per_mm_plane"], 2)})
            if cam.name == "ego_camera" and not depth_off(self.ablation):
                # the head camera's own depth under the same pixel: how far it lies off the plane (a check, not a fix)
                dep = dep if dep is not None else getattr(self.backend, "ego_depth", lambda: None)()
                if dep is not None:
                    pd, _ = dep.point_at(cam.K, cam.distortion, px)
                    if pd is not None:
                        row["depth_point_off_plane_mm"] = round(float((np.asarray(pd, float) - p0) @ n) * 1000, 1)
            rows.append(row)
        if not pts:
            return {"ok": False, "name": name, "plane": words, "points": rows,
                    "error": "no marked pixel's ray meets the plane in front of its camera; nothing stored"}
        out: dict[str, Any] = {"ok": True, "name": name, "plane": words}
        if len(pixels) == 1:
            self.state.points[name] = pts[0]
            out.update({"xyz": _r(pts[0]), **{k: v for k, v in rows[0].items() if k not in ("xyz",)}, "stored": [name]})
        else:
            stored = []
            for i, row in enumerate(rows, 1):
                if "xyz" in row:
                    self.state.points[f"{name}_{i}"] = np.asarray(row["xyz"], float)
                    stored.append(f"{name}_{i}")
            out["points"] = rows
            circ = g.circle_on_plane(pts, n) if len(pts) >= 3 else None
            if circ is not None:
                self.state.points[name] = circ["centre"]
                stored.append(name)
                out["circle"] = {"centre": _r(circ["centre"]), "diameter_m": round(circ["diameter_m"], 4),
                                 "residuals_mm": [round(float(x), 1) for x in circ["residuals_mm"]],
                                 "rms_mm": round(circ["rms_mm"], 1),
                                 "note": f"the circle through the points in this plane, stored as `{name}`; residuals: "
                                         f"each point's distance from the circle (+ outside)"}
            elif len(pts) == 2:
                mid = (pts[0] + pts[1]) / 2
                self.state.points[name] = mid
                stored.append(name)
                out["midpoint"] = _r(mid)
                out["distance_m"] = round(float(np.linalg.norm(pts[0] - pts[1])), 4)
            out["stored"] = stored
        # The tool's plane description explains the values once for all calls.
        return out

    def _locate_depth(self, name, cam, pixel, snap) -> dict[str, Any]:
        """Use head-camera depth to locate the surface under a pixel in a single view."""
        if cam.name != "ego_camera":
            return {"ok": False, "error": "one view works only in ego_camera (it has depth); mark wrist views in pairs"}
        dep = getattr(self.backend, "ego_depth", lambda: None)()
        if dep is None:
            return {"ok": False, "error": "no depth available now; mark the point in two cameras"}
        p, n = dep.point_at(cam.K, cam.distortion, pixel)
        if p is None:
            why = ("the robot itself is at that pixel (its own points are left out); move the hand away or use two cameras"
                   if getattr(dep, "last_robot_hidden", 0) >= 3 else
                   "no depth under that pixel (a shiny, transparent or very dark spot, or the edge of an object); "
                   "mark a nearby point or use two cameras")
            return {"ok": False, "error": why}
        self.state.points[name] = p
        h = float(g.over_table(snap, p))
        rep = {"ok": True, "name": name, "xyz": _r(p), "height_over_table_m": round(h, 3),
               "from": f"depth ({n} depth points)", "stored": True,
               "what": "the point on the surface the head camera sees under this pixel (not the centre of an object)"}
        on = self._object_at(p)
        if on is not None:          # Also report the object centre when the pixel lies on a measured surface.
            o = self.state.objects[on]
            rep["on_object"] = {"object": f"#{on}" + (f" `{o['name']}`" if o.get("name") else ""),
                                "its_centre": o["centre"], "measured_at_decision": o.get("measured_at")}
            try:     # a thin object: the depth under the pixel is on the side facing the camera
                mid = float(o["extents_m"][1])
            except Exception:  # noqa: BLE001
                mid = None
            if mid is not None and mid < 0.02:
                rep["thin_object"] = (f"`{self.object_words(on)}` is thin ({mid * 100:.1f} cm across): this depth point "
                                      f"lies on its side facing the head camera, up to about its width from its middle; "
                                      f"`plane` (a pixel on it intersected with a plane it is known to lie on, e.g. in a "
                                      f"wrist camera from close up) measures such a point from nearer")
        notes = []
        if getattr(dep, "last_edge", 0.0) > 0:
            notes.append(f"the pixel is on an edge: {100 * dep.last_edge:.0f}% of the depth around it lies more than 1 cm "
                         f"further away, so the point may mix the object and what is behind it")
        if h < -0.003:
            notes.append(f"the point is {-100 * h:.1f} cm below the table surface, which no object can be")
        elif h < 0.004:
            notes.append("the point is at the table surface: the depth sees the table here (something thinner than "
                         "about 1 cm, or a pixel just off the object, does not show in depth)")
        if notes:
            rep["depth_warning"] = "; ".join(notes) + (
                " (a pixel well inside the object, or two cameras, measures it better; for a small object, two views from "
                "close up: `measure_object` in a wrist camera under one name from hand positions at least 3 cm apart)")
        return rep

    def _object_at(self, p) -> int | None:
        """The measured object whose map cells hold this point, if any."""
        if self.hm is None:
            return None
        i, j, ok = self.hm.cells_of(np.asarray(p, float)[None, :2])
        if not ok[0]:
            return None
        oid = int(self.hm.label[i[0], j[0]])
        return oid if oid in self.state.objects else None

    def export_state(self) -> dict[str, Any]:
        """The executor's episode memory (what the model's earlier calls established), as JSON: saved with every
        decision so an episode stopped by an infrastructure failure can be resumed.
        The height map is not saved: it is rebuilt from the head camera at the next observation."""
        st = self.state
        objs = {str(k): {**{kk: vv for kk, vv in o.items() if kk != "points"},
                         "points": np.round(np.asarray(o.get("points", []), float), 4).tolist()} for k, o in st.objects.items()}
        return {"points": {k: np.asarray(v).tolist() for k, v in st.points.items()},
                "posture": {k: list(v) for k, v in st.posture.items()}, "object_diameter": dict(st.object_diameter),
                "object_diameter_posture": dict(st.object_diameter_posture),
                "thumb_stage": {k: list(v) for k, v in st.thumb_stage.items()},
                "objects": objs, "names": dict(st.names), "next_id": st.next_id, "motions": st.motions,
                "safety_stopped": st.safety_stopped,
                "before_direct": {k: list(v) for k, v in st.before_direct.items()},
                "last_target": {k: dict(v) for k, v in st.last_target.items()},
                # Keep the first wrist view for triangulation after a restart.
                "wrist_views": self.export_wrist_views()}

    def import_state(self, d: dict[str, Any]) -> None:
        st = self.state
        st.points = {k: np.asarray(v, float) for k, v in d.get("points", {}).items()}
        st.posture = {k: tuple(v) for k, v in d.get("posture", {}).items()}
        st.object_diameter = dict(d.get("object_diameter", {}))
        st.object_diameter_posture = dict(d.get("object_diameter_posture", {}))
        st.thumb_stage = {k: (str(v[0]), float(v[1]), float(v[2])) for k, v in d.get("thumb_stage", {}).items()}
        objs = d.get("objects", {})
        st.objects = {int(k): {**o, "points": np.asarray(o.get("points", []), float)} for k, o in objs.items()
                      if str(k).isdigit()}          # Only numeric keys identify objects.
        st.names = {k: int(v) for k, v in d.get("names", {}).items()}
        st.next_id = int(d.get("next_id", max(st.objects, default=0) + 1))
        st.motions = int(d.get("motions", 0))
        st.safety_stopped = bool(d.get("safety_stopped", False))
        st.before_direct = {k: tuple(v) for k, v in d.get("before_direct", {}).items()}
        st.last_target = {k: dict(v) for k, v in d.get("last_target", {}).items()}
        self.import_wrist_views(d.get("wrist_views") or {})
        self._relabel = bool(st.objects)          # put the ids back on the map at its first update

    # ── arm ───────────────────────────────────────────────────────────────

    ORIENT_AXES = ("posture_axis", "palm_normal", "finger_direction", "thumb_side", "points", "hand_vector")

    def _axis_now(self, side: str, name: str, snap) -> tuple[np.ndarray | None, str]:
        """A hand axis in the base frame now: palm normal, finger direction, thumb side, or the current
        posture's own axis (pinch axis, cylinder axis, bar axis, pointing direction); or any other axis the posture
        library names for the current posture (`posture_axis_names`: the hook for per-posture axes such as a contact
        finger direction or a contact-face normal; the tool schema's enum decides which a model may name)."""
        if name not in ("posture_axis", *self.posture_axis_names(side, snap)):
            return np.asarray(g.hand_axes(snap, side)[name], float), name
        post, _ = self.posture_now(side, snap)
        axes = self.posture_axes_hand(side, post)
        if not axes:
            return None, ""
        key = name if name in axes else next(iter(axes))
        _, rot = g.hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
        return rot @ np.asarray(axes[key], float), key

    def posture_first_axis_name(self, side: str, snap, post=None) -> str | None:
        """The name the library gives the posture's own axis (object_axis, bar_axis, pinch_axis, ...)."""
        if post is None:
            post, _ = self.posture_now(side, snap)
        names = list(self.posture_axes_hand(side, post)) if post is not None else []
        return names[0] if names else None

    def posture_axis_names(self, side: str, snap, post=None) -> list[str]:
        """The named axes of the hand's posture (or of `post`) beyond the first (library `axes`), e.g. finger_row."""
        if post is None:
            post, _ = self.posture_now(side, snap)
        return list(self.posture_axes_hand(side, post))[1:] if post is not None else []

    def _joint_paths(self) -> bool:
        return (self.cfg.trajectory == "continuous" and getattr(self.backend, "step_mode", "") == "joint"
                and hasattr(self.backend, "step_path"))

    def reference_choice(self, a: dict[str, Any]) -> tuple[str | None, str]:
        """(canonical reference, error): see geometry.reference_spec (any hand point, a point between two, an offset
        along the hand axes)."""
        return g.reference_spec(a)

    def hand_rotations_to_base(self, side: str, a: dict[str, Any], snap) -> dict[str, Any]:
        """`rotate_frame: "hand"`: `rotate_deg` and each `via[].rotate_deg` are given along the hand's axes now
        (thumb side, palm normal, finger direction); turn them into base-frame rotation vectors."""
        ax = g.hand_axes(snap, side)
        m = np.column_stack([ax["thumb_side"], ax["palm_normal"], ax["finger_direction"]])
        out = dict(a)
        off = a.get("reference_offset")
        if (a.get("reference_offset_frame") or "hand") == "base" and off is not None and len(off) == 3:
            # a base-frame offset becomes the offset fixed to the hand that points that way now
            out["reference_offset"] = (m.T @ np.asarray(off, float)).tolist()
            out["reference_offset_frame"] = "hand"
        if (a.get("rotate_frame") or "base") != "hand":
            return out
        conv = (lambda v: None if v is None else (list(v) if len(v) != 3 else (m @ np.asarray(v, float)).tolist()))
        out.update({"rotate_frame": "base", "rotate_deg": conv(a.get("rotate_deg"))})
        if a.get("via"):
            out["via"] = [{**v, "rotate_deg": conv(v.get("rotate_deg"))} for v in a["via"]]
        return out

    def move_palm(self, a: dict[str, Any]) -> dict[str, Any]:
        """The joint layout: one joint path through `via` / the approach point to the target, the fingers
        changing on the way with `shape_on_the_way`, hard checks + clearance report (paths.py). Elsewhere (the
        offline replay, the legacy TCP layout): straight steps, each re-aimed from the measured pose."""
        if (a.get("rotate_frame") or "base") not in ("base", "hand"):
            return {"ok": False, "error": "rotate_frame must be base or hand"}
        if (a.get("reference_offset_frame") or "hand") not in ("base", "hand"):
            return {"ok": False, "error": "reference_offset_frame must be hand or base"}
        a = self.hand_rotations_to_base(a["hand"], a, self.backend.snapshot(with_images=False))
        ref, err = self.reference_choice(a)
        if err:
            return {"ok": False, "error": err}
        a = {**a, "reference": ref}
        sh0 = a.get("shape_on_the_way") or {}
        if g.split_at(g.split_offset(ref)[0])[1] is not None and (sh0.get("posture") or "none") in ("none", ""):
            try:      # reference_at outside the range / no posture: refused here, before anything is planned
                self.reference_hand(a["hand"], ref, self.backend.snapshot(with_images=False))
            except Exception as e:  # noqa: BLE001 - PostureError / ValueError: the words are for the model
                return {"ok": False, "error": str(e)}
        if self._joint_paths():
            return self.move_palm_path(a)
        sh = a.get("shape_on_the_way") or {}
        given = [k for k, on in (("via", a.get("via")), ("shape_on_the_way", (sh.get("posture") or "none") not in ("none", "")),
                                 ("assume", a.get("assume"))) if on]
        if given:   # name only what was given (an ablation's removed fields must not be named)
            return {"ok": False, "error": f"{', '.join(given)} {'needs' if len(given) == 1 else 'need'} the joint layout"}
        if a.get("until_blocked_mm") is not None:
            return self._probe_tcp(a)
        if a.get("press_mm") is not None:
            return {"ok": False, "error": "press_mm requires until_blocked_mm"}
        side = a["hand"]
        extra: dict[str, Any] = {}
        if a.get("orient") is not None:
            if a.get("rotate_deg") is not None:
                return {"ok": False, "error": "give `orient` or `rotate_deg`, not both"}
            snap = self.backend.snapshot(with_images=False)
            rv, orep, err = self._orient_rv(side, a["orient"], snap)
            if err:
                return {"ok": False, "error": err}
            extra["orient"] = orep
            a = {**a, "rotate_deg": [float(x) for x in np.degrees(rv)], "orient": None}
        if a.get("dry_run"):
            return {"ok": False, "error": "move_palm dry_run needs the joint layout", **extra}
        ap = a.get("approach")
        if ap is None:
            return {**self._move_palm_once(a), **extra}
        d = np.asarray(ap.get("from") or [0, 0, 1.0], float)
        if np.linalg.norm(d) < 1e-6:
            return {"ok": False, "error": "approach.from must be a direction (not zero)"}
        d = d / np.linalg.norm(d)
        if float(ap.get("distance_m") or 0) <= 0:           # distance 0 = no approach point (as in path mode)
            return {**self._move_palm_once({**a, "approach": None}), **extra}
        dist = float(np.clip(ap.get("distance_m"), 0.01, 0.15))
        snap = self.backend.snapshot(with_images=False)
        ref_h, _ = self.reference_hand(side, a.get("reference"), snap)
        target, err = self._palm_target(a, g.to_base(snap, side, ref_h))
        if err:
            return {"ok": False, "error": err}
        pre = target + d * dist
        leg1 = {**a, "to": [float(x) for x in pre], "to_point": None, "offset": None, "by": None, "approach": None}
        extra["approach_point"] = _r(pre)
        r1 = self._move_palm_once(leg1)
        if r1.get("stop") != "arrived":
            return {**r1, **extra, "target": _r(target),
                    "detail": f"stopped on the way to the approach point ({dist * 100:.0f} cm from the "
                              f"target): {r1.get('detail') or r1.get('stop') or r1.get('error')}"}
        leg2 = {**a, "to": [float(x) for x in target], "to_point": None, "offset": None, "by": None,
                "rotate_deg": None, "approach": None}
        r2 = self._move_palm_once(leg2)
        if r2.get("stop") == "refused":
            r2 = {**r2, "detail": f"the hand is at the approach point; the last straight leg was refused: {r2.get('detail')}"}
        return {**r2, **extra, "approach_leg": {"steps": r1.get("steps"), "error_mm": r1.get("error_mm")}}

    def _palm_target(self, a: dict[str, Any], g0: np.ndarray) -> tuple[np.ndarray | None, str]:
        """`to` (absolute) | `to_point` (+ `by` as its offset) | `by` alone (relative). `offset` is the pre-0.3
        name of the offset (kept for recorded calls)."""
        if a.get("to") is not None and (a.get("to_point") is not None or a.get("by") is not None):
            return None, ("give `to` alone or `by` alone" if calibration_off(self.ablation) else
                          "give `to` alone, `to_point` (with `by` as an offset), or `by` alone")
        if a.get("to_point") is not None:
            if a["to_point"] not in self.state.points:
                return None, f"no located point named {a['to_point']!r}; located: {sorted(self.state.points)}"
            target = self.state.points[a["to_point"]].copy()
            off = a.get("by") if a.get("by") is not None else a.get("offset")
            return target + (np.asarray(off, float) if off is not None else 0.0), ""
        if a.get("to") is not None:
            return np.asarray(a["to"], float) + (np.asarray(a["offset"], float) if a.get("offset") is not None else 0.0), ""
        if a.get("by") is not None:
            return g0 + np.asarray(a["by"], float), ""
        return None, f"give {target_words(self.ablation)}"

    def _probe_tcp(self, a):
        """Straight translations with measured feedback on a TCP backend."""
        b, side = self.backend, a["hand"]
        if not getattr(b, "supports_probe", False):
            return {"ok": False, "error": "This backend does not support until_blocked_mm"}
        if (a.get("press_mm") not in (None, 0) or a.get("approach") or a.get("orient")
                or np.any(a.get("rotate_deg") or [0, 0, 0]) or a.get("dry_run")):
            return {"ok": False, "error": "TCP probing supports a straight translation only, without extra pressure"}
        mm = float(a["until_blocked_mm"])
        if not 0.5 <= mm <= min(10., 1000 * b.max_step_m, 1000 * self.cfg.step_m):
            return {"ok": False, "error": "Invalid probe increment in mm"}
        snap = b.snapshot(with_images=False)
        ref, label = self.reference_hand(side, a.get("reference"), snap)
        start = g.to_base(snap, side, ref)
        goal, err = self._palm_target(a, start)
        if err:
            return {"ok": False, "error": err}
        delta = goal - start
        length = float(np.linalg.norm(delta))
        if not np.isfinite(length) or length < .0005:
            return {"ok": False, "error": "Probe needs a finite translation of at least 0.5 mm"}
        if snap.faults:
            self.state.safety_stopped = True
            return {"ok": False, "stop": "safety_stop", "detail": "; ".join(snap.faults)}
        end_tcp = snap.tcp_p[side] + delta
        env = b.envelope or {}
        if "box_min" in env and (np.any(end_tcp < env["box_min"]) or np.any(end_tcp > env["box_max"])):
            return {"ok": False, "stop": "refused", "detail": "probe outside workspace"}
        n = int(np.ceil(length * 1000 / mm - 1e-9))
        if n > self.cfg.max_steps:
            return {"ok": False, "error": "Probe exceeds step budget"}
        direction = delta / length
        point, first, log = start, None, []
        stop, detail = "arrived", ""
        for i in range(n):
            step = min(mm, length * 1000 - i * mm)
            out = b.step_arm(side, direction * (step / 1000), np.zeros(3), note=f"probe {i+1}/{n}")
            now = b.snapshot(with_images=False)
            if out.safety_stop or now.faults:
                self.state.safety_stopped = True
                stop, detail = "safety_stop", out.refusal or "; ".join(now.faults)
                break
            if not out.executed:
                stop, detail = "refused", out.refusal
                break
            pos = g.to_base(now, side, ref)
            moved = float((pos - point) @ direction) * 1000
            log.append([round(step, 3), round(moved, 3)])
            point = pos
            slow = step >= .5 and moved < self.cfg.until_blocked_ratio * step
            if out.detail.get("last_stop") or out.detail.get("stalled") or (slow and first is not None):
                first = first or i + 1
                stop = "blocked"
                break
            first = i + 1 if slow else None
        if stop == "arrived" and (first or np.linalg.norm(goal - point) * 1000 > self.cfg.arrive_tolerance_mm):
            stop = "ended_short"
        return {"ok": stop in ("arrived", "blocked"), "hand": side, "stop": stop, "detail": detail,
                "steps": f"{len(log)}/{n}", "reference": label, "reference_start": _r(start),
                "reference_end": _r(point), "target": _r(goal), "until_blocked_mm": mm,
                "contact_step": first if stop == "blocked" else None, "step_log_mm": log}

    def _move_palm_once(self, a: dict[str, Any]) -> dict[str, Any]:
        """Legacy step mode (replay, TCP layout): one straight line in steps re-aimed from the measured pose."""
        side = a["hand"]
        snap = self.backend.snapshot(with_images=False)
        ref_h, ref_label = self.reference_hand(side, a.get("reference"), snap)
        g0 = g.to_base(snap, side, ref_h)
        given = [k for k in ("to", "to_point", "by") if a.get(k) is not None]
        if not given and a.get("rotate_deg") is not None:
            a = {**a, "by": [0.0, 0.0, 0.0]}     # a turn in place
        target, err = self._palm_target(a, g0)
        if err:
            return {"ok": False, "error": err}
        rv = np.asarray(a["rotate_deg"] if a.get("rotate_deg") is not None else [0, 0, 0], float)
        r_total = Rotation.from_rotvec(np.radians(rv))
        # Final TCP pose: rotate about the reference point, then translate it to the target.
        tcp0 = snap.tcp_p[side]
        tcp_goal = target + r_total.apply(tcp0 - g0)
        dist = float(np.linalg.norm(tcp_goal - tcp0))
        ang = float(np.linalg.norm(rv))
        env = getattr(self.backend, "envelope", None) or {}
        if env.get("box_min") and env.get("box_max") and (np.any(tcp_goal < np.asarray(env["box_min"]) - 1e-6)
                                                          or np.any(tcp_goal > np.asarray(env["box_max"]) + 1e-6)):
            return {"ok": False, "hand": side, "stop": "refused", "steps": "0",
                    "detail": f"the target puts the TCP at {_r(tcp_goal)}, outside the workspace box "
                              f"{env['box_min']}..{env['box_max']} m; nothing moved"}
        n = max(1, int(np.ceil(max(dist / self.cfg.step_m, ang / self.cfg.step_deg))))
        if n > self.cfg.max_steps:
            return {"ok": False, "error": f"motion of {dist * 100:.1f} cm / {ang:.0f} deg needs {n} steps; the limit per call is {self.cfg.max_steps} (move in parts)"}
        r_goal = r_total * Rotation.from_quat(np.r_[snap.tcp_q[side][1:], snap.tcp_q[side][0]])   # tcp_q is wxyz
        stop, detail = "arrived", ""
        done_steps, lags = 0, []
        e_start_steps = np.asarray(self.backend.holding_offset(side), float) if hasattr(self.backend, "holding_offset") else None
        # Allow extra steps for accumulated tracking error while respecting the backend step limit.
        extra = n // 2 + 2
        for k in range(1, n + extra + 1):
            cur = self.backend.snapshot(with_images=False)
            # Re-aim at the goal each step from the MEASURED pose (no drift build-up).
            r_cur = Rotation.from_quat(np.r_[cur.tcp_q[side][1:], cur.tcp_q[side][0]])
            rest_p, rest_r = tcp_goal - cur.tcp_p[side], np.degrees((r_goal * r_cur.inv()).as_rotvec())
            if k > n and np.linalg.norm(rest_p) < 0.003 and np.linalg.norm(rest_r) < 1.0:
                break
            left = max(1, n - k + 1)
            dp, rot_step = rest_p / left, rest_r / left
            # ... capped at one normal step (the orientation too: each step otherwise adds the service's
            # small re-anchoring rotation)
            dp *= min(1.0, self.cfg.step_m / max(float(np.linalg.norm(dp)), 1e-9))
            rot_step *= min(1.0, self.cfg.step_deg / max(float(np.linalg.norm(rot_step)), 1e-9))
            out = self.backend.step_arm(side, dp, rot_step, note=f"move_palm {k}/{n}")
            if out.safety_stop:
                self.state.safety_stopped = True
                stop, detail = "safety_stop", out.refusal
                break
            if not out.executed:
                stop, detail = "refused", out.refusal
                break
            done_steps += 1
            after = self.backend.snapshot(with_images=False)
            if after.faults:   # e.g. the e-stop pressed during this step: not a contact
                self.state.safety_stopped = True
                stop, detail = "safety_stop", "; ".join(after.faults)
                break
            lag = float(np.linalg.norm((cur.tcp_p[side] + dp) - after.tcp_p[side]))
            lags.append(round(lag * 1000, 1))
            if out.detail.get("stalled") or (a.get("stop_on_contact") and lag * 1000 > self.cfg.stall_mm):
                near = self.backend.near_joint_limits(side, margin_deg=self.cfg.limit_classify_deg)
                if near:   # Lag near a joint limit can look like contact.
                    stop, detail = "stopped_at_joint_limit", f"the arm lagged its command by {lag * 1000:.1f} mm with {', '.join(near)}"
                else:   # the label follows stop_on_contact
                    stop = "stopped_on_contact" if a.get("stop_on_contact") else "ended_short"
                    detail = f"the arm lagged its command by {lag * 1000:.1f} mm (something held it)"
                break
        end = self.backend.snapshot(with_images=False)
        g1 = g.to_base(end, side, ref_h)
        # judged on the reference point the model moves (g1), not on the TCP
        short_mm = float(np.linalg.norm(g1 - target)) * 1000
        if stop == "arrived" and short_mm > self.cfg.arrive_tolerance_mm:
            # The arm tracked each step but fell short of the final target.
            near = self.backend.near_joint_limits(side, margin_deg=self.cfg.limit_classify_deg)
            if near:
                stop, detail = "stopped_at_joint_limit", f"ended {short_mm:.0f} mm short with {', '.join(near)}"
            elif a.get("stop_on_contact"):
                stop, detail = "stopped_on_contact", f"ended {short_mm:.0f} mm short of the target"
            else:
                stop, detail = "ended_short", f"ended {short_mm:.0f} mm short of the target"
        after_stop = None
        if stop in ("stopped_on_contact", "stopped_at_joint_limit", "ended_short"):
            after_stop = self._hold_after_stop(side, e_start_steps, f"move_palm {stop}")   # keeps its last command
        return {"ok": stop in ("arrived", "stopped_on_contact", "stopped_at_joint_limit", "ended_short"), "hand": side,
                "stop": stop, "detail": detail, **({"after_stop": after_stop} if after_stop else {}),
                "steps": f"{done_steps}/{n}", "reference": ref_label, "reference_start": _r(g0), "reference_end": _r(g1),
                "target": _r(target), "error_mm": round(float(np.linalg.norm(g1 - target)) * 1000, 1),
                "lowest_tip_over_table_cm": round(g.lowest_tip_over_table(end, side) * 100, 1),
                "wrist_camera_over_table_cm": (None if g.wrist_camera_over_table(end, side) is None
                                               else round(g.wrist_camera_over_table(end, side) * 100, 1)),
                "_step_lag_mm": lags}   # evidence only: per-step lag behind the command (stall_mm tuning)

    # ── hand ──────────────────────────────────────────────────────────────

    def _require_condition(self, tool: str):
        allowed = {"multifinger": {"set_hand_shape", "close_hand", "set_hand_joints", "move_fingertip"},
                   "gripper": {"gripper"}}[self.condition]
        if tool not in allowed:
            raise ValueError(f"{tool} is not available in the {self.condition} condition")

    def _hand_clearance(self, side, snap, q_list_deg) -> dict[str, Any] | None:
        """The clearance report of a finger motion (the arm still): rows of this hand's joints."""
        if self.hm is None or not hasattr(self.backend, "arm_now"):
            return None
        q14 = self.backend.arm_now()
        hands = {s: np.radians(np.asarray(snap.hand_deg[s], float)) for s in ("left", "right")}
        rows = [(q14, hands)] + [(q14, {**hands, side: np.radians(np.asarray(q, float))}) for q in q_list_deg]
        return self.clearance_of(rows, [side], getattr(self, "_assume", []))

    def _command_hand(self, side, joints_deg, note) -> tuple[bool, str, Snapshot]:
        out = self.backend.step_hand(side, np.asarray(joints_deg, float), note=note)
        if out.safety_stop:
            self.state.safety_stopped = True
        snap = self.backend.snapshot(with_images=False)
        if snap.faults:
            self.state.safety_stopped = True
            return False, "; ".join(snap.faults), snap
        return out.executed and not out.safety_stop, out.refusal, snap

    def set_hand_shape(self, side, posture, value, keep_reference=None, dry_run=False) -> dict[str, Any]:
        """Change posture in place (wrist still) along a collision-free finger
        route (`we_robot.hands.transition`); a kinematic pre-check of the whole
        change (fingertips over the table, finger contact) refuses it before
        anything moves. `dry_run` returns the plan without moving.
        `keep_reference` (config `actions.keep_reference`, not a model
        argument; off by default) is the registered variant
        where the arm moves so the new posture's reference point lands where
        the current one is."""
        self._require_condition("set_hand_shape")
        return self._change_shape(side, posture, value, keep_reference, dry_run, f"set_hand_shape {posture} {value}")

    def _change_shape(self, side, posture, value, keep_reference, dry_run, note) -> dict[str, Any]:
        from we_robot.hands.transition import plan as finger_route

        size_note = None
        if self.library.get(posture).param == "diameter_mm" and value is not None:
            # power, sphere, disk: `value` is the object's diameter. The fingers pre-open wider (the posture's
            # preshape); the reference point is that of an object of that diameter; close_hand then closes down to it.
            pp = self.library.get(posture)
            lo, hi = pp.range(side)
            if not lo - 1e-6 <= float(value) <= hi + 1e-6:
                raise ValueError(f"{posture} diameter {value:g} mm is outside {lo:g}..{hi:g} mm")
            diameter = float(value)
            value = min(hi, diameter + self._preshape_mm(posture))
            size_note = (f"fingers opened to the {value:g} mm shape; the reference point is the {pp.reference_kind.replace('_', ' ')} "
                         f"of a {diameter:g} mm object; close with close_hand target {diameter:g}")
            if diameter + self._preshape_mm(posture) > hi + 1e-6:
                # a value clipped to the posture's range is said
                size_note += (f" (the preshape, {diameter + self._preshape_mm(posture):g} mm, is above {posture}'s upper "
                              f"limit {hi:g} mm; the fingers open to {hi:g} mm, only {hi - diameter:g} mm wider than "
                              f"the object)")
            if not dry_run:
                self.set_object_diameter(side, posture, diameter)
        keep = self.cfg.keep_reference if keep_reference is None else bool(keep_reference)
        q_new = self.library.joints_deg(side, posture, value)
        snap = self.backend.snapshot(with_images=False)
        q_now = snap.hand_deg[side].copy()
        current, _ = self.posture_now(side, snap)
        old_h, old_label = self.reference_hand(side, "posture", snap)
        new_p = self.library.get(posture)
        # the reference at this value: the contact midpoint at this opening, an object of the given diameter, a hook's at
        # this closure
        new_h, new_label = self.posture_ref(side, posture, diameter if size_note else value)
        origin, rot = g.hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
        dp_total = rot @ (old_h - new_h) if keep else np.zeros(3)
        route = finger_route(self.library, side, q_now, current, posture, value, col=self._finger_checker(side))
        # Cut the route into steps: <= shape_step_deg of finger travel and <= step_m of arm motion each.
        wps = route.waypoints
        seg_len = [float(np.abs(b - a).max()) for a, b in zip(wps[:-1], wps[1:])]
        total = sum(seg_len) or 1.0
        arm_n = int(np.ceil(np.linalg.norm(dp_total) / self.cfg.step_m))
        steps = []                                   # (joints_deg, fraction of the arm motion)
        done = 0.0
        for (a, b), ln in zip(zip(wps[:-1], wps[1:]), seg_len):
            k = max(1, int(np.ceil(ln / self.cfg.shape_step_deg)), int(np.ceil(arm_n * ln / total)))
            for i in range(1, k + 1):
                steps.append((a + (b - a) * i / k, (done + ln * i / k) / total))
            done += ln
        plan = self._shape_plan(side, snap, [(q_now, 0.0)] + steps, dp_total, route)
        body_check = getattr(self.backend, "hand_path_problems", None)
        if body_check is not None and np.linalg.norm(dp_total) < 1e-6:
            why = body_check(side, [q_now] + [q for q, _ in steps])
            if why:
                plan["problems"].append(why)
        plan.update({"keep_reference": keep, "from_reference": old_label, "to_reference": new_label,
                     "reference_now": _r(origin + rot @ old_h), "arm_moves_cm": _r(dp_total * 100, 1),
                     "steps": len(steps), "finger_route": route.route})
        if size_note:
            plan["preshape"] = size_note
        clear = None if keep else self._hand_clearance(side, snap, [q for q, _ in steps])
        cl = {"clearance": clear} if clear else {}
        tw = [w for w in plan.get("warnings", []) if "below the table surface" in w]
        warn = {"warning": "; ".join(tw)} if tw else {}
        if dry_run:
            return {"ok": True, "dry_run": True, "hand": side, "posture": posture, "value": value,
                    "would_be_refused": bool(plan["problems"]), **warn, "plan": plan, **cl}
        if plan["problems"]:
            return {"ok": False, "hand": side, "posture": posture, "value": value,
                    "refused": "pre-check: " + "; ".join(plan["problems"]) + ". Nothing moved.", "plan": plan, **cl}
        ok, why = True, ""
        tcp0 = snap.tcp_p[side].copy()
        for k, (q_k, u) in enumerate(steps, 1):
            if k > 1 or np.linalg.norm(dp_total) > 1e-4:
                cur = self.backend.snapshot(with_images=False)
                if cur.faults:
                    self.state.safety_stopped = True
                    ok, why = False, "; ".join(cur.faults)
                    break
            if np.linalg.norm(dp_total) > 1e-4:
                out = self.backend.step_arm_hand(side, tcp0 + dp_total * u - cur.tcp_p[side], np.zeros(3), q_k,
                                                 note=f"{note} {k}/{len(steps)}")
            else:
                out = self.backend.step_hand(side, q_k, note=f"{note} {k}/{len(steps)}")
            if out.safety_stop:
                self.state.safety_stopped = True
            if not out.executed or out.safety_stop:
                ok, why = False, f"step {k}/{len(steps)}: {out.refusal}"
                break
        snap = self.backend.snapshot(with_images=False)
        self.state.motions += 1
        self.state.thumb_stage.pop(side, None)      # the posture's own joints now (or somewhere on the route)
        if ok:
            self.state.posture[side] = (posture, value)
        else:
            self.state.posture.pop(side, None)      # somewhere along the route: let the state infer it
        lag = np.abs(snap.hand_deg[side] - q_new)
        contact = self.is_contact_posture(posture)
        ref_end = g.to_base(snap, side, new_h)
        return {"ok": ok, "hand": side, "posture": posture, "value": value, **({"refused": why} if not ok else {}),
                **({"preshape": size_note} if size_note else {}), "finger_route": route.route,
                "reference": f"{posture} reference ({'between the contact points' if contact else new_p.reference_kind})",
                "reference_end": _r(ref_end),
                "reference_moved_mm": round(float(np.linalg.norm(ref_end - (origin + rot @ old_h))) * 1000, 1),
                "arm_moved_cm": _r((snap.tcp_p[side] - tcp0) * 100, 1),
                "thumb_index_tip_mm": round(g.aperture_mm(snap, side), 1),
                # Report commanded entry gaps for each finger. The narrowest gap can limit the grasp.
                "thumb_to_fingertips_mm": self._thumb_tip_gaps(side, q_new),
                **self._opening_facts(side, posture, value, q_new, snap.hand_deg[side]),
                "fingers_not_following": [f for i, f in enumerate(FINGERS)
                                          if lag[i * 4:i * 4 + 4].max() > 15],
                "lowest_tip_over_table_cm": round(g.lowest_tip_over_table(snap, side) * 100, 1), **warn, **cl}

    @staticmethod
    def _thumb_tip_gaps(side: str, q_deg) -> dict[str, float]:
        """Thumb tip to each other fingertip (mm) on the hand model at these joints."""
        try:
            t = np.asarray(g.hand_point_hand(side, "thumb_tip", q_deg))
            return {f: round(float(np.linalg.norm(np.asarray(g.hand_point_hand(side, f"{f}_tip", q_deg)) - t)) * 1000, 0)
                    for f in ("index", "middle", "ring", "little")}
        except Exception:  # noqa: BLE001 - a fact only
            return {}

    def _preshape_mm(self, posture: str) -> float:
        """Use the posture's preshape clearance in mm, with `power_preshape_mm` as the fallback."""
        p = self.library.get(posture)
        if p.preshape_mm is None:
            return float(self.cfg.power_preshape_mm)
        return float(p.preshape_mm)

    def _opening_facts(self, side, posture, value, q_cmd, q_meas) -> dict[str, Any]:
        """A contact posture's opening, measured and commanded (both from joints on the hand model), and when they
        differ by more than 5 mm, which joints stand off their command."""
        if not self.is_contact_posture(posture) or value is None:
            return {}
        return _aperture_vs_command(self.library.get(posture), value, self.opening_mm(side, posture, q_meas),
                                    q_cmd=q_cmd, q_meas=q_meas, names=_joint_names(side))

    # ── low-level hand and arm control (give the model the low level too) ────────────

    def _hand_command(self, side, snap) -> np.ndarray:
        """Keep the command on untouched fingers so a partial update preserves the grip. Fall back to measured
        positions when the backend cannot supply commands."""
        get = getattr(self.backend, "hand_command_deg", None)
        q = get(side) if get is not None else None
        return np.asarray(q, float).copy() if q is not None and len(q) == 20 else snap.hand_deg[side].copy()

    def set_hand_joints(self, side, joints_deg=None, finger=None, finger_joints_deg=None, dry_run=False,
                        note="set_hand_joints", relative=False, relative_to="command",
                        stop_at_contact=False) -> dict[str, Any]:
        """Set joint angles directly: all 20 (`joints_deg`, the hand's joint order) or one finger's 4
        (`finger` + `finger_joints_deg`). Values outside the joint limits are clipped (reported). The
        fingers move straight to the target in steps; the same pre-check as a posture change (fingertips
        over the table; finger-finger clearance is reported) runs first."""
        from types import SimpleNamespace

        from we_robot.kinematics import Hand

        snap = self.backend.snapshot(with_images=False)
        q_now = self._hand_command(side, snap)
        if relative_to not in ("command", "measured"):
            return {"ok": False, "error": "relative_to must be command or measured"}
        # what relative values are added to
        base = q_now if relative_to == "command" else np.asarray(snap.hand_deg[side], float)
        q_t = q_now.copy()
        if joints_deg is not None:
            if len(joints_deg) != 20:
                return {"ok": False, "error": "joints_deg needs 20 values (thumb cmc_flex, cmc_abd, mcp, ip; then index, "
                                              "middle, ring, little: mcp_flex, mcp_abd, pip, dip)"}
            q_t = np.asarray(joints_deg, float) + (base if relative else 0.0)
        elif finger is not None and finger_joints_deg is not None:
            if finger not in FINGERS or len(finger_joints_deg) != 4:
                return {"ok": False, "error": f"give finger (one of {list(FINGERS)}) and its 4 joint angles"}
            i = FINGERS.index(finger) * 4
            q_t[i:i + 4] = np.asarray(finger_joints_deg, float) + (base[i:i + 4] if relative else 0.0)
        else:
            return {"ok": False, "error": "give joints_deg (20 values) or finger + finger_joints_deg (4 values)"}
        h = Hand(side)
        lo, hi = np.degrees(h.lower), np.degrees(h.upper)
        clipped = [f"{h.names[i]} {q_t[i]:.1f} -> {np.clip(q_t[i], lo[i], hi[i]):.1f}" for i in range(20)
                   if not lo[i] - 1e-6 <= q_t[i] <= hi[i] + 1e-6]
        q_t = np.clip(q_t, lo, hi)
        extra = {"clipped_to_limits": clipped} if clipped else {}
        if relative:
            extra["computed_from"] = (f"the {relative_to} joints {[round(float(v), 1) for v in base]} plus your changes; "
                                      "the fingers move from their command")
        extra["stop_at_contact"] = bool(stop_at_contact)
        return self._hand_to(side, snap, q_now, q_t, dry_run, note, extra, stop_at_contact=stop_at_contact)

    def _hand_to(self, side, snap, q_now, q_t, dry_run, note, extra, stop_at_contact=False) -> dict[str, Any]:
        from types import SimpleNamespace

        clear_f, pair = self._finger_checker(side).path_clearance(np.radians(q_now), np.radians(q_t))
        route = SimpleNamespace(ok=clear_f >= 0.0005, clearance_m=clear_f, route=f"straight ({pair or 'no close pair'})")
        k = max(1, int(np.ceil(float(np.abs(q_t - q_now).max()) / self.cfg.direct_step_deg)))
        steps = [(q_now + (q_t - q_now) * i / k, 0.0) for i in range(1, k + 1)]
        plan = self._shape_plan(side, snap, [(q_now, 0.0)] + steps, np.zeros(3), route)
        plan["steps"] = k
        body_check = getattr(self.backend, "hand_path_problems", None)
        if body_check is not None:
            why = body_check(side, [q_now] + [q for q, _ in steps])
            if why:
                plan["problems"].append(why)
        clear = self._hand_clearance(side, snap, [q for q, _ in steps])
        cl = {"clearance": clear} if clear else {}
        tw = [w for w in plan.get("warnings", []) if "below the table surface" in w]
        if tw:
            extra = {**extra, "warning": "; ".join(tw)}
        if dry_run:
            return {"ok": True, "dry_run": True, "hand": side, "target_deg": _r(q_t, 1), **extra,
                    "would_be_refused": bool(plan["problems"]), "plan": plan, **cl}
        if plan["problems"]:
            return {"ok": False, "hand": side, "refused": "pre-check: " + "; ".join(plan["problems"]) + ". Nothing moved.",
                    "plan": plan, **extra, **cl}
        ok, why = True, ""
        prev_cmd, prev_meas = np.asarray(q_now, float), np.asarray(snap.hand_deg[side], float)
        runs = {f: 0 for f in FINGERS}
        stopped: dict[str, dict] = {}
        frozen: dict[str, np.ndarray] = {}     # stop_at_contact: a stopped finger keeps the command it stopped at
        for i, (q_k, _) in enumerate(steps, 1):
            if frozen:
                q_k = np.asarray(q_k, float).copy()
                for f, v in frozen.items():
                    q_k[4 * FINGERS.index(f):4 * FINGERS.index(f) + 4] = v
            ok, why, s_k = self._command_hand(side, q_k, f"{note} {i}/{k}")
            if not ok:
                why = f"step {i}/{k}: {why}"
                break
            meas = np.asarray(s_k.hand_deg[side], float)
            for fi, f in enumerate(FINGERS):   # the fingers' own rule (close_hand's), finger by finger
                sl = slice(4 * fi, 4 * fi + 4)
                c = float(np.abs(q_k[sl] - prev_cmd[sl]).max())
                moved = float(np.abs(meas[sl] - prev_meas[sl]).max())
                behind = float(np.abs(q_k[sl] - meas[sl]).max())
                hit = c >= self.cfg.direct_stop_min_command_deg and moved < self.cfg.stall_ratio * c \
                    and behind > self.cfg.direct_stop_lag_deg
                runs[f] = runs[f] + 1 if hit else 0
                if f not in stopped and (runs[f] >= self.cfg.contact_confirm_steps or (hit and i == k)):
                    first = i - runs[f] + 1
                    stopped[f] = {"from_step": f"{first}/{k}",
                                  "fingertip_at": _r(g.to_base(s_k, side, g._hand(side).tips(np.radians(meas))[f]))}
                    if stop_at_contact:
                        frozen[f] = np.asarray(q_k[sl], float).copy()
                        stopped[f]["command_kept_from_step"] = f"{i}/{k} (stop_at_contact: no further steps for it)"
            prev_cmd, prev_meas = np.asarray(q_k, float), meas
        if frozen:
            q_t = np.asarray(q_t, float).copy()
            for f, v in frozen.items():
                q_t[4 * FINGERS.index(f):4 * FINGERS.index(f) + 4] = v
        if self.state.posture.get(side):
            self.state.before_direct[side] = self.state.posture[side]
        self.state.posture.pop(side, None)   # not a library posture any more (the state infers one if it matches)
        self.state.motions += 1
        snap = self.backend.snapshot(with_images=False)
        lag = np.abs(snap.hand_deg[side] - q_t)
        for fi, f in enumerate(FINGERS):
            sl = slice(4 * fi, 4 * fi + 4)
            if f not in stopped and float(lag[sl].max()) > 15:
                stopped[f] = {"from_step": "by the end",
                              "fingertip_at": _r(g.to_base(snap, side, g._hand(side).tips(np.radians(snap.hand_deg[side]))[f]))}
            if f in stopped:
                stopped[f]["short_of_command_deg"] = round(float(lag[sl].max()), 1)
                # Identify each joint more than 3 degrees from its command, including abduction.
                nm = _joint_names(side)
                off = {nm[4 * fi + j]: [round(float(q_t[4 * fi + j]), 1), round(float(snap.hand_deg[side][4 * fi + j]), 1)]
                       for j in range(4) if abs(float(snap.hand_deg[side][4 * fi + j] - q_t[4 * fi + j])) > 3.0}
                if off:
                    stopped[f]["joints_off_command"] = off
        contact = {"fingers_stopped": stopped,
                   "about_it": "a finger that stops following its command is blocked: by an object, another finger, "
                               "or the end of its travel. It keeps its last command, so it keeps pressing on what "
                               "blocks it."} if stopped else {}
        grip = self._grip_facts(side, snap)
        return {"ok": ok, "hand": side, **({"refused": why} if not ok else {}), **extra,
                "target_deg": _r(q_t, 1), "measured_deg": _r(snap.hand_deg[side], 1), **contact, **grip,
                "fingers_not_following": [f for i, f in enumerate(FINGERS) if lag[i * 4:i * 4 + 4].max() > 15],
                "finger_clearance_mm": round(clear_f * 1000, 1),
                **({"fingers_touching_each_other": (f"on the way, {pair or 'two finger parts'} overlap by "
                                                    f"{-clear_f * 1000:.1f} mm (fingers touching each other is reported, "
                                                    f"not refused)")} if clear_f < 0 else {}),
                "thumb_index_tip_mm": round(g.aperture_mm(snap, side), 1),
                "lowest_tip_over_table_cm": round(g.lowest_tip_over_table(snap, side) * 100, 1), **cl}

    def _grip_facts(self, side, snap) -> dict[str, Any]:
        """Report thumb-to-pad distances and the nearest object to each pad after direct finger control."""
        out: dict[str, Any] = {}
        try:
            pads = g.pad_points(snap, side)
            out["thumb_pad_to_mm"] = {FINGER_SHORT.get(f, f): round(float(np.linalg.norm(pads[f] - pads["thumb"])) * 1000, 1)
                                      for f in FINGERS if f != "thumb"}
        except Exception:  # noqa: BLE001 - facts the report can do without
            pass
        near = getattr(self, "pads_near", None)
        if near is not None:
            n = near(snap, side)
            if n:
                out["pads_nearest"] = {FINGER_SHORT.get(f, f): v for f, v in n.items()}
        return out

    def move_fingertip(self, side, finger, by=None, to=None, dry_run=False, point="tip") -> dict[str, Any]:
        """One finger's point by `by` or to `to` (base frame): `move_fingertips` with one move."""
        if (by is None) == (to is None):
            return {"ok": False, "error": "give exactly one of `by`, `to`"}
        return self.move_fingertips(side, [{"finger": finger, "point": point, "target": by if by is not None else to}],
                                    by is not None, "base", dry_run)

    FINGERTIP_POINTS = ("tip", "pad", "distal", "middle", "proximal")

    def _finger_point_fn(self, side, h, finger, point):
        """(q rad -> point in the hand frame) for any point of that finger, or None when the name is not one."""
        from we_robot.hands import fingertip_ik

        if point == "tip":
            return lambda q: h.tips(q)[finger]
        if point == "pad":
            return lambda q: fingertip_ik.pads(h, q)[finger]
        short = FINGER_SHORT[finger]
        if point not in (*self.FINGERTIP_POINTS, *g.HAND_POINT_JOINTS[short]):
            return None
        name = f"{short}_{point}"
        return lambda q: g.hand_point_hand(side, name, np.degrees(q))

    @staticmethod
    def _solve_finger_point(h, q0, finger, fn, goal_h, tolerance_mm=3.0):
        """That finger's 4 joints putting fn(q) at goal_h (hand frame): the pad solver's terms for any point."""
        from scipy.optimize import least_squares

        from we_robot.hands.fingertip_ik import FLEX, IKResult

        q0 = np.asarray(q0, float)
        idx = [FINGERS.index(finger) * 4 + k for k in range(4)]
        lower, upper = h.lower[idx].copy(), h.upper[idx].copy()
        for n, i in enumerate(idx):
            if i % 4 in FLEX:
                lower[n] = max(lower[n], 0.0)
        seed = np.clip(q0[idx], lower, upper)

        def full(v):
            q = q0.copy()
            q[idx] = v
            return q

        def residual(v):
            return np.concatenate([(fn(full(v)) - goal_h) * 1000.0, np.atleast_1d((v[3] - 0.75 * v[2]) * 5.0),
                                   (v - seed) * 0.2])

        r = least_squares(residual, seed, bounds=(lower, upper), max_nfev=400)
        res = float(np.linalg.norm(fn(full(r.x)) - goal_h) * 1000)
        return IKResult(q=full(r.x), residual_mm={finger: res}, ok=res <= tolerance_mm)

    def move_fingertips(self, side, moves, relative=False, frame="base", dry_run=False, start_from="command",
                        stop_at_contact=False) -> dict[str, Any]:
        """Move one or more finger points together. Each move supplies {finger, point, target}. The target is
        a point or, with `relative`, a
        displacement; in `frame` base (robot base frame, m) or hand (along the hand's axes now: thumb side, palm
        normal, finger direction; an absolute point is then measured from the palm centre). Each finger's 4 joints
        come from IK for its point (the wrist and the fingers not named keep their command); the fingers move
        together; then a short closed loop per finger (as before)."""
        from we_robot.kinematics import Hand

        from we_robot.hands import fingertip_ik

        if frame not in ("base", "hand"):
            return {"ok": False, "error": "frame must be base or hand"}
        if start_from not in ("command", "measured"):
            return {"ok": False, "error": "start_from must be command or measured"}
        if not moves:
            return {"ok": False, "error": "give at least one finger move"}
        names = [m.get("finger") for m in moves]
        if any(f not in FINGERS for f in names):
            return {"ok": False, "error": f"finger must be one of {list(FINGERS)}"}
        if len(set(names)) != len(names):
            return {"ok": False, "error": "each finger at most once per call"}
        snap = self.backend.snapshot(with_images=False)
        h = Hand(side)
        q_meas = snap.hand_deg[side].copy()
        q_cmd0 = self._hand_command(side, snap)
        # where each named finger's point starts and its joints are solved from:
        # command = the finger as commanded (a press on something stays as it was: new command = old command moved),
        # measured = the finger where it is (a press on something ends)
        q_now = q_cmd0.copy() if start_from == "command" else q_meas
        origin, rot = g.hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
        m_axes = rot @ g.hand_axes_matrix(side)            # columns: thumb side, palm normal, finger direction (base)
        palm = origin + rot @ g.named_point_hand(side, "palm_centre", q_meas)
        plan = []
        for m in moves:
            finger, point = m["finger"], m.get("point") or "tip"
            fn = self._finger_point_fn(side, h, finger, point)
            if fn is None:
                short = FINGER_SHORT[finger]
                return {"ok": False, "error": f"point for the {finger}: one of {', '.join(self.FINGERTIP_POINTS)} or its "
                                              f"joints {', '.join(g.HAND_POINT_JOINTS[short])}"}
            tv = np.asarray(m.get("target") or [], float)
            if tv.shape != (3,):
                return {"ok": False, "error": f"{finger}: target must be [x, y, z]"}
            start = origin + rot @ fn(np.radians(q_now))
            vec = m_axes @ tv if frame == "hand" else tv
            goal = start + vec if relative else (palm + vec if frame == "hand" else vec)
            # The joints are solved from where the finger measures (the IK needs a real configuration); with start_from
            # command the joint CHANGE that moves the measured point by (goal - commanded point) is added to the
            # command, so a zero move leaves the command exactly as it was
            meas_pt = origin + rot @ fn(np.radians(q_meas))
            goal_ik = goal if start_from == "measured" else meas_pt + (goal - start)
            def solve(goal_pt):
                gh = rot.T @ (goal_pt - origin)
                if point == "pad":
                    return fingertip_ik.solve_pad(h, np.radians(q_meas), finger, gh)
                if point == "tip":
                    return fingertip_ik.solve(h, np.radians(q_meas), {finger: gh}, tolerance_mm=3.0)
                return self._solve_finger_point(h, np.radians(q_meas), finger, fn, gh)

            res = solve(goal_ik)
            sl_m = slice(4 * FINGERS.index(finger), 4 * FINGERS.index(finger) + 4)
            q_f = np.degrees(res.q)[sl_m]
            # the change between the solution for the goal and the solution for staying put, added to the start
            # joints (the solver's own preferences cancel out: a zero move changes nothing, from either start)
            q_stay = np.degrees(solve(meas_pt).q)[sl_m]
            base_f = q_cmd0[sl_m] if start_from == "command" else q_meas[sl_m]
            q_f = np.clip(base_f + (q_f - q_stay), np.degrees(h.lower[sl_m]), np.degrees(h.upper[sl_m]))
            plan.append({"finger": finger, "point": point, "fn": fn, "start": start, "goal": goal, "res": res,
                         "q_f": q_f, "goal_ik": goal_ik})

        def facts(p):
            return {"finger": p["finger"], "point": p["point"], f"{p['point']}_start": _r(p["start"]),
                    f"{p['point']}_goal": _r(p["goal"]), "ik_residual_mm": round(p["res"].residual_mm[p["finger"]], 1)}

        single = len(plan) == 1
        refused = []
        for p in plan:
            if p["res"].ok:
                continue
            finger, point, res = p["finger"], p["point"], p["res"]
            nearest = origin + rot @ p["fn"](res.q)
            # which of the finger's joints are at a limit at the closest solution
            sl_r = slice(4 * FINGERS.index(finger), 4 * FINGERS.index(finger) + 4)
            qd, lo_d, hi_d = np.degrees(res.q[sl_r]), np.degrees(h.lower[sl_r]), np.degrees(h.upper[sl_r])
            nm = _joint_names(side)[sl_r]
            lim = [f"{nm[j]} {qd[j]:.0f} (its {'lower' if abs(qd[j] - lo_d[j]) < abs(qd[j] - hi_d[j]) else 'upper'} limit "
                   f"{(lo_d[j] if abs(qd[j] - lo_d[j]) < abs(qd[j] - hi_d[j]) else hi_d[j]):.0f})"
                   for j in range(4) if min(abs(qd[j] - lo_d[j]), abs(qd[j] - hi_d[j])) < 3.0]
            f = {**facts(p), **({"closest_has_at_limit": lim} if lim else {}),
                 "refused": f"the {finger} {point} cannot reach that point with the wrist where it is (closest "
                            f"{res.residual_mm[finger]:.0f} mm away, at {_r(nearest)}); move the palm first. Nothing moved."}
            refused.append(f)
        if refused:
            if single:
                return {"ok": False, "hand": side, **refused[0]}
            return {"ok": False, "hand": side, "refused": "; ".join(r["refused"] for r in refused),
                    "fingers": {FINGER_SHORT[p["finger"]]: next((r for r in refused if r["finger"] == p["finger"]), facts(p))
                                for p in plan}}
        q_cmd = self._hand_command(side, snap)              # the other fingers keep their command
        q_goal = q_cmd.copy()
        pressing = {}
        for p in plan:
            sl_f = slice(4 * FINGERS.index(p["finger"]), 4 * FINGERS.index(p["finger"]) + 4)
            q_goal[sl_f] = p["q_f"]                         # this finger: from start_from (see above)
            beyond = float(np.abs(q_cmd[sl_f] - q_meas[sl_f]).max())
            if beyond > 3.0 and start_from == "measured":
                pressing[FINGER_SHORT[p["finger"]]] = round(beyond, 1)
        label = "move_fingertip " + ", ".join(p["finger"] for p in plan)
        extra = facts(plan[0]) if single else {}
        extra["computed_from"] = (f"{start_from}: each named finger's point started where the finger is "
                                  + ("commanded" if start_from == "command" else "measured")
                                  + " and its joints were solved from there")
        extra["stop_at_contact"] = bool(stop_at_contact)
        if frame == "hand":
            extra["frame"] = "hand (thumb side, palm normal, finger direction" + ("" if relative else "; from the palm centre") + ")"
        if pressing:
            # a finger held beyond where it measures (pressing on something) gets a new command
            # solved from where it IS, so that press ends; said, not prevented
            extra["press_released"] = {f: f"its command was {d:g} deg beyond where it measured (it was pressing on "
                                          f"something); the new command is solved from where it is, so that press ends"
                                       for f, d in pressing.items()}
        rep = self._hand_to(side, snap, q_cmd, q_goal, dry_run, label, extra, stop_at_contact=stop_at_contact)
        if not single:
            rep["fingers"] = {FINGER_SHORT[p["finger"]]: facts(p) for p in plan}
        if not dry_run and rep.get("ok"):
            # Correct errors over 2 mm on unblocked fingers by adding the joint shortfall to the command, up to twice and at most 6 degrees per joint.
            cmd = np.asarray(rep.get("target_deg", q_goal), float)
            lo_h, hi_h = np.degrees(h.lower), np.degrees(h.upper)
            corrections, last_err = 0, {}
            blocked = set(rep.get("fingers_stopped") or {})
            for _ in range(2):
                end = self.backend.snapshot(with_images=False)
                nxt, push = cmd.copy(), False
                for p in plan:
                    f = p["finger"]
                    # the MEASURED point against where the measured point should go, and the joints against the solution
                    # for it (with start_from command a press already held is not a shortfall to push on)
                    err = float(np.linalg.norm(g.to_base(end, side, p["fn"](np.radians(end.hand_deg[side]))) - p["goal_ik"])) * 1000
                    sl = slice(4 * FINGERS.index(f), 4 * FINGERS.index(f) + 4)
                    short = (p["q_f"] - (q_cmd0[sl] - q_meas[sl] if start_from == "command" else 0.0)) - end.hand_deg[side][sl]
                    # Stop correcting as soon as a finger stops following, even below the larger reporting threshold.
                    if (err <= 2.0 or f in blocked or f in (rep.get("fingers_not_following") or [])
                            or float(np.abs(short).max()) < 0.5 or (f in last_err and err > 0.7 * last_err[f])):
                        last_err[f] = 0.0      # there, blocked by something, or no longer closing in: do not push harder
                        continue
                    last_err[f] = err
                    nxt[sl] = np.clip(cmd[sl] + np.clip(short, -6.0, 6.0), lo_h[sl], hi_h[sl])
                    push = True
                if not push:
                    break
                r2 = self._hand_to(side, end, cmd, nxt, False, label + " correction", {})
                if not r2.get("ok"):
                    rep["correction_refused"] = r2.get("refused") or r2.get("error") or "refused"
                    break
                blocked |= set(r2.get("fingers_stopped") or {})
                if r2.get("fingers_stopped"):
                    rep.setdefault("fingers_stopped", {}).update(r2["fingers_stopped"])
                rep["fingers_not_following"] = r2.get("fingers_not_following") or []
                cmd, corrections = np.asarray(r2.get("target_deg", nxt), float), corrections + 1
                rep["measured_deg"] = r2.get("measured_deg", rep.get("measured_deg"))
            end = self.backend.snapshot(with_images=False)
            for p in plan:
                sl = slice(4 * FINGERS.index(p["finger"]), 4 * FINGERS.index(p["finger"]) + 4)
                pe = g.to_base(end, side, p["fn"](np.radians(end.hand_deg[side])))
                out = {f"{p['point']}_end": _r(pe),
                       f"{p['point']}_error_mm": round(float(np.linalg.norm(pe - p["goal_ik"])) * 1000, 1)}
                if float(np.linalg.norm(p["goal_ik"] - p["goal"])) > 0.001:
                    out["measured_point_goal"] = (f"{_r(p['goal_ik'])}: the finger was commanded "
                                                  f"{np.linalg.norm(p['start'] - g.to_base(snap, side, p['fn'](np.radians(q_meas)))) * 1000:.0f} mm "
                                                  f"beyond where it measured, so the measured point aims this far short of "
                                                  f"the goal ({p['point']}_error_mm is from here)")
                pushed = float(np.abs(cmd[sl] - q_goal[sl]).max())   # beyond the first command
                if pushed > 0.05:
                    # the closed loop pushed this finger's command beyond the first solution
                    out["command_pushed_deg"] = round(pushed, 1)
                if single:
                    rep.update(out)
                else:
                    rep["fingers"][FINGER_SHORT[p["finger"]]].update(out)
            rep["corrections"] = corrections
            if corrections:
                # the report's facts after the corrections, not after the first move
                rep["target_deg"] = _r(cmd, 1)
                rep.update(self._grip_facts(side, end))
                rep["thumb_index_tip_mm"] = round(g.aperture_mm(end, side), 1)
                rep["lowest_tip_over_table_cm"] = round(g.lowest_tip_over_table(end, side) * 100, 1)
                if "clearance" in rep:
                    rep["clearance_note"] = "the clearance section is for the first move, before the corrections"
        return rep

    def set_arm_joints(self, side, joints_deg, dry_run=False, relative=False) -> dict[str, Any]:
        """Arm joint angles (7, deg): the TCP pose they give (forward kinematics) is reached in small steps
        through the step service, whose IK chooses the elbow; the report gives the joints reached. `relative`:
        the 7 values are added to the measured joints."""
        fk = getattr(self.backend, "tcp_from_joints", None)
        if fk is None:
            return {"ok": False, "error": "this backend has no arm kinematics"}
        if len(joints_deg) != 7:
            return {"ok": False, "error": "joints_deg needs 7 values (J1..J7, degrees)"}
        if relative:
            joints_deg = (np.degrees(np.asarray(self.backend.arm_joints(side), float))
                          + np.asarray(joints_deg, float)).tolist()
        if getattr(self.backend, "step_mode", "tcp") == "joint":
            return self._arm_joints_direct(side, np.asarray(joints_deg, float), dry_run)
        p, r_goal = fk(side, np.radians(np.asarray(joints_deg, float)))
        snap = self.backend.snapshot(with_images=False)
        r_now = Rotation.from_quat(np.r_[snap.tcp_q[side][1:], snap.tcp_q[side][0]])
        rot = np.degrees((r_goal * r_now.inv()).as_rotvec())
        if dry_run:
            return {"ok": True, "dry_run": True, "hand": side, "tcp_target": _r(p), "rotation_deg": _r(rot, 1),
                    "move_cm": round(float(np.linalg.norm(p - snap.tcp_p[side])) * 100, 1)}
        rep = self.move_palm({"hand": side, "reference": "tcp", "to": p.tolist(), "to_point": None, "offset": None,
                              "by": None, "rotate_deg": rot.tolist(), "stop_on_contact": True})
        rep["joints_target_deg"] = _r(joints_deg, 1)
        rep["joints_reached_deg"] = _r(np.degrees(self.backend.arm_joints(side)), 1)
        return rep

    def _arm_joints_direct(self, side, q_deg, dry_run) -> dict[str, Any]:
        """Joint mode: interpolate the arm's joints in steps of <= step_deg, each checked (whole body) and
        flown exactly; stop on contact the way move_palm does (the arm lagging its command)."""
        lim = getattr(self.backend, "arm_joint_limits_deg", lambda s: None)(side)
        clipped = []
        if lim is not None:
            lo, hi = lim
            clipped = [f"J{i + 1} {q_deg[i]:.1f} -> {np.clip(q_deg[i], lo[i], hi[i]):.1f}" for i in range(7)
                       if not lo[i] <= q_deg[i] <= hi[i]]
            q_deg = np.clip(q_deg, lo, hi)
        w = getattr(self.backend, "wrist_envelope", lambda: None)()
        if w is not None:
            # the coupled wrist: |J7| <= f(|J6|) - margin, J7 brought inside it (reported)
            from we_robot.body import wrist_max_roll

            cap = float(np.degrees(wrist_max_roll(w[0], np.radians(q_deg[5])) - w[1]))
            if abs(q_deg[6]) > cap:
                clipped.append(f"J7 {q_deg[6]:.1f} -> {np.sign(q_deg[6]) * cap:.1f} (the coupled wrist allows |J7| up to "
                               f"{cap:.0f} at J6 {q_deg[5]:.1f})")
                q_deg = np.asarray(q_deg, float).copy()
                q_deg[6] = np.sign(q_deg[6]) * cap
        q0 = np.degrees(self.backend.arm_joints(side))
        n = max(1, int(np.ceil(float(np.abs(q_deg - q0).max()) / self.cfg.step_deg)))
        p_goal, _ = self.backend.tcp_from_joints(side, np.radians(q_deg))
        extra = {"joints_target_deg": _r(q_deg, 1), **({"clipped_to_limits": clipped} if clipped else {})}
        if hasattr(self.backend, "step_arm_path") and getattr(self.backend, "step_mode", "") == "joint":
            # Monitor stalls and bound both joint rotation and TCP travel between waypoints. A small joint rotation can move the TCP a long way at full reach.
            while n < 64:
                pts = [self.backend.tcp_from_joints(side, np.radians(q0 + (q_deg - q0) * k / n))[0] for k in range(n + 1)]
                if max(float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:])) <= self.cfg.step_m:
                    break
                n *= 2
            qs = [np.radians(q0 + (q_deg - q0) * k / n) for k in range(1, n + 1)]
            snap = self.backend.snapshot(with_images=False)
            q14 = self.backend.arm_now()
            hands = {s: np.radians(np.asarray(snap.hand_deg[s], float)) for s in ("left", "right")}
            rows = [(q14.copy(), hands)]
            for qk in qs:
                r = rows[-1][0].copy()
                r[slice(0, 7) if side == "left" else slice(7, 14)] = qk
                rows.append((r, hands))
            clear = self.clearance_of(rows, [side], getattr(self, "_assume", []))
            if clear:
                extra["clearance"] = clear
            if dry_run:
                why = self.backend.check_arm_path(side, qs)
                return {"ok": not why, "dry_run": True, "would_be_refused": bool(why), "detail": why, "hand": side,
                        "waypoints": n, "tcp_target": _r(p_goal),
                        "move_cm": round(float(np.linalg.norm(p_goal - snap.tcp_p[side])) * 100, 1), **extra}
            e_start = np.asarray(self.backend.holding_offset(side), float) if hasattr(self.backend, "holding_offset") else None
            out = self.backend.step_arm_path(side, qs, note=f"set_arm_joints path of {n}")
            if out.executed:
                self.state.motions += 1
            stop, detail = "arrived", ""
            if out.safety_stop:
                self.state.safety_stopped = True
                stop, detail = "safety_stop", out.refusal
            elif not out.executed:
                stop, detail = "refused", out.refusal
            elif out.detail.get("refused_after_waypoints"):
                stop = "ended_short"
                detail = (f"Stopped after {out.detail['refused_after_waypoints']} of "
                          f"{out.detail['of']} waypoints: {out.refusal}")
            elif out.detail.get("last_stop"):
                ls = out.detail["last_stop"]
                from we_harness.paths import split_near

                near = self.backend.near_joint_limits(side, margin_deg=self.cfg.limit_classify_deg)
                at_limit, others = split_near(ls.get("joint"), near)
                stop = "stopped_at_joint_limit" if at_limit else "stopped_on_contact"
                detail = (f"the arm stopped following {int(ls.get('progress', 0) * 100)}% of the way ({ls.get('joint')} "
                          f"lagged {ls.get('lag_deg')} deg)" + (f" with {', '.join(at_limit)}" if at_limit else
                          f"; {ls.get('joint')} is not near a limit, so something held the arm"
                          + (f" (also near a limit: {', '.join(others)})" if others else "")))
                extra["after_stop"] = self._hold_after_stop(side, e_start, f"set_arm_joints {stop}: hold here")
            end = self.backend.snapshot(with_images=False)
            if end.faults:
                self.state.safety_stopped = True
                stop, detail = "safety_stop", "; ".join(end.faults)
            reached = np.degrees(self.backend.arm_joints(side))
            return {"ok": stop in ("arrived", "stopped_on_contact", "stopped_at_joint_limit"), "hand": side, "stop": stop,
                    "detail": detail, **extra, "joints_reached_deg": _r(reached, 1),
                    "max_joint_error_deg": round(float(np.abs(reached - q_deg).max()), 1), "waypoints": n,
                    "tcp_end": _r(end.tcp_p[side]), "lowest_tip_over_table_cm": round(g.lowest_tip_over_table(end, side) * 100, 1)}
        if dry_run:
            snap = self.backend.snapshot(with_images=False)
            return {"ok": True, "dry_run": True, "hand": side, "steps": n, "tcp_target": _r(p_goal),
                    "move_cm": round(float(np.linalg.norm(p_goal - snap.tcp_p[side])) * 100, 1), **extra}
        stop, detail, lags = "arrived", "", []
        e_start_steps = np.asarray(self.backend.holding_offset(side), float) if hasattr(self.backend, "holding_offset") else None
        for k in range(1, n + 1):
            q_k = q0 + (q_deg - q0) * k / n
            p_cmd, _ = self.backend.tcp_from_joints(side, np.radians(q_k))
            out = self.backend.step_arm_joints(side, np.radians(q_k), note=f"set_arm_joints {k}/{n}")
            if out.safety_stop:
                self.state.safety_stopped = True
                stop, detail = "safety_stop", out.refusal
                break
            if not out.executed:
                stop, detail = "refused", out.refusal
                break
            after = self.backend.snapshot(with_images=False)
            if after.faults:
                self.state.safety_stopped = True
                stop, detail = "safety_stop", "; ".join(after.faults)
                break
            lag = float(np.linalg.norm(p_cmd - after.tcp_p[side]))
            lags.append(round(lag * 1000, 1))
            if lag * 1000 > self.cfg.stall_mm:
                near = self.backend.near_joint_limits(side, margin_deg=self.cfg.limit_classify_deg)
                stop = "stopped_at_joint_limit" if near else "stopped_on_contact"
                detail = f"the arm lagged its command by {lag * 1000:.1f} mm" + (f" with {', '.join(near)}" if near else "")
                break
        if stop in ("stopped_on_contact", "stopped_at_joint_limit"):
            extra["after_stop"] = self._hold_after_stop(side, e_start_steps, f"set_arm_joints {stop}")
        end = self.backend.snapshot(with_images=False)
        reached = np.degrees(self.backend.arm_joints(side))
        return {"ok": stop in ("arrived", "stopped_on_contact", "stopped_at_joint_limit"), "hand": side, "stop": stop,
                "detail": detail, **extra, "joints_reached_deg": _r(reached, 1),
                "max_joint_error_deg": round(float(np.abs(reached - q_deg).max()), 1),
                "tcp_end": _r(end.tcp_p[side]), "lowest_tip_over_table_cm": round(g.lowest_tip_over_table(end, side) * 100, 1),
                "_step_lag_mm": lags}

    def _shape_plan(self, side, snap, steps, dp_total, route) -> dict[str, Any]:
        """Kinematic prediction of a posture change along its steps (each step
        sampled 4x finer): lowest fingertip and wrist camera over the table,
        closest approach to the other hand, plus the finger route's clearance.
        Obstacles other than the table and the other hand are not modelled
        (nothing knows where objects are except the model)."""
        from we_robot.kinematics import Pose

        other = "left" if side == "right" else "right"
        other_pts = list(g.hand_points(snap, other).values())
        cam = snap.cameras.get(g.WRIST[side])
        low_tip, low_cam, gap = (np.inf, 0.0), (np.inf, 0.0), np.inf
        for (qa, ua), (qb, ub) in zip(steps[:-1], steps[1:]):
            for s in np.linspace(0, 1, 5):
                u = ua + (ub - ua) * s
                p = snap.tcp_p[side] + dp_total * u
                pts = g._points().points(side, Pose(tuple(p), tuple(snap.tcp_q[side])), np.radians(qa + (qb - qa) * s))
                z = min(g.over_table(snap, v) for key, v in pts.items() if key != "tcp")
                if z < low_tip[0]:
                    low_tip = (z, u)
                if cam is not None:
                    cz = g.over_table(snap, cam.T_world_optical[:3, 3] + dp_total * u)
                    if cz < low_cam[0]:
                        low_cam = (cz, u)
                gap = min(gap, min(float(np.linalg.norm(a - b)) for a in pts.values() for b in other_pts))
        problems = []
        if low_tip[0] < self.cfg.shape_tip_floor_m:
            problems.append(f"a fingertip would come to {low_tip[0] * 100:.1f} cm over the table ({low_tip[1]:.0%} of the arm motion; "
                            f"floor {self.cfg.shape_tip_floor_m * 100:.1f} cm): raise the hand by at least "
                            f"{(self.cfg.shape_tip_floor_m - low_tip[0]) * 100 + 0.5:.1f} cm first")
        if cam is not None and low_cam[0] < self.cfg.shape_camera_floor_m:
            problems.append(f"the {side} wrist camera would come to {low_cam[0] * 100:.1f} cm over the table "
                            f"(floor {self.cfg.shape_camera_floor_m * 100:.1f} cm): raise the hand first")
        warnings = []
        if not problems and low_tip[0] < 0.0:
            # Warn when fingertips would dip below the table, even within the allowed floor margin.
            warnings.append(f"a fingertip would come to {low_tip[0] * 100:.1f} cm, below the table surface, at {low_tip[1]:.0%} "
                            f"of the change (allowed down to {self.cfg.shape_tip_floor_m * 100:.1f} cm): it would press on "
                            f"the table on the way; {-low_tip[0] * 100 + 0.3:.1f} cm higher keeps every fingertip above it")
        if not route.ok:
            msg = f"no finger route without fingers touching each other ({route.route}; {route.clearance_m * 1000:.1f} mm)"
            (problems if self.cfg.refuse_finger_contact else warnings).append(msg)
        return {"lowest_tip_over_table_cm": round(low_tip[0] * 100, 1),
                "lowest_wrist_camera_over_table_cm": None if cam is None else round(low_cam[0] * 100, 1),
                "finger_clearance_mm": round(route.clearance_m * 1000, 1), "closest_to_other_hand_cm": round(gap * 100, 1),
                "problems": problems, **({"warnings": warnings} if warnings else {})}

    def _hold_after_stop(self, side: str, e_start, note: str) -> str:
        """Report the remaining press after a stop without sending a new command. Resetting to measured joints
        can release pressure and cause springback."""
        b = self.backend
        pr = b.press_after_stop(side, e_start) if hasattr(b, "press_after_stop") else None
        return pr["words"] if pr else "the arm keeps its last command"

    def close_hand(self, side, posture, target, squeeze_mm=None, start_from="tighter", thumb=None) -> dict[str, Any]:
        self._require_condition("close_hand")
        if start_from not in ("tighter", "command", "measured"):
            return {"ok": False, "error": "start_from must be tighter, command or measured"}
        self._close_start_from = start_from
        if side == "both":
            return self._close_both(posture, float(target), squeeze_mm, thumb)
        return self._close(side, posture, float(target), squeeze_mm, thumb)

    def _close(self, side, posture, target, squeeze_mm=None, thumb=None) -> dict[str, Any]:
        """One hand: drive the closing (`_close_gen`) step by step through the backend."""
        gen = self._close_gen(side, posture, target, squeeze_mm, thumb)
        try:
            q, note = next(gen)
            while True:
                q, note = gen.send(self._command_hand(side, q, note))
        except StopIteration as e:
            rep = e.value
        self.state.motions += 1
        return rep

    def _close_both(self, posture, target, squeeze_mm=None, thumb=None) -> dict[str, Any]:
        """Both hands close together: every step commands both hands at once, each hand judged on its
        own; a hand that has stopped (contact) keeps its hold while the other goes on."""
        if not hasattr(self.backend, "step_hands"):
            reps = {s: self._close(s, posture, target, squeeze_mm, thumb) for s in ("left", "right")}
            return {"ok": all(r.get("ok") for r in reps.values()), "hand": "both", "together": False, **reps}
        gens = {s: self._close_gen(s, posture, target, squeeze_mm, thumb) for s in ("left", "right")}
        pending, reps = {}, {}
        for s, gen in gens.items():
            try:
                pending[s] = next(gen)
            except StopIteration as e:
                reps[s] = e.value
        while pending:
            out = self.backend.step_hands({s: q for s, (q, _) in pending.items()},
                                          note="; ".join(f"{s} {n}" for s, (_, n) in pending.items()))
            if out.safety_stop:
                self.state.safety_stopped = True
            snap = self.backend.snapshot(with_images=False)
            if snap.faults:
                self.state.safety_stopped = True
                res = (False, "; ".join(snap.faults), snap)
            else:
                res = (out.executed and not out.safety_stop, out.refusal, snap)
            nxt = {}
            for s in pending:
                try:
                    nxt[s] = gens[s].send(res)
                except StopIteration as e:
                    reps[s] = e.value
            pending = nxt
        self.state.motions += 1
        return {"ok": all(r.get("ok") for r in reps.values()), "hand": "both", "together": True,
                "left": reps["left"], "right": reps["right"]}

    def gripper_tool(self, side, width_mm, close) -> dict[str, Any]:
        self._require_condition("gripper")
        lo, hi = self.gripper.width_range(side)
        if close:
            p = self.gripper.posture
            rep = self._close(side, p.name, p.range(side)[0])
            from we_robot.hands.gripper import INTERFACE_VERSION

            rep["interface"] = INTERFACE_VERSION
            # the gripper speaks in widths (thumb-index fingertip distance); the closing itself runs on its posture, whose
            # parameter is its contact opening: give the widths the same facts are at
            wd = lambda v: None if v is None else round(float(p.tip_gap_mm(side, v)), 1)  # noqa: E731
            rep["widths_mm"] = {"stopped_at": wd(rep.get("stopped_at")), "hold_command": wd(rep.get("hold_command")),
                                "measured_now": rep.get("thumb_index_tip_mm"),
                                "note": "gripper widths (thumb-index fingertip distance, the `width_mm` this tool "
                                        "takes); the other numbers in this report are the posture's contact opening"}
            return rep
        if width_mm is None:
            return {"ok": False, "error": "give width_mm, or close: true"}
        w = min(max(float(width_mm), lo), hi) if float(width_mm) <= hi + 1e-6 else float(width_mm)
        self.gripper.joints_deg(side, width_mm)          # refuses a width wider than the hand opens
        # the gripper's width is the thumb-index fingertip distance; the library (v2) keys its posture by contact opening
        rep = self._change_shape(side, self.gripper.posture.name, self.gripper.param_for(side, w), False, False,
                                 f"gripper {width_mm}")
        return {"ok": rep["ok"], "hand": side, "width_mm_commanded": round(w, 1), "width_mm_measured": rep.get("thumb_index_tip_mm"),
                "finger_route": rep.get("finger_route"), **({"refused": rep["refused"]} if not rep["ok"] else {})}

    @staticmethod
    def _along(hist, j: int, f: str) -> tuple[float, float] | None:
        """(commanded, measured) travel of finger f's contact point along its closing direction (toward the opposing
        contact points; the grasp axis of the command at the last step) since step j, or None without contact points."""
        c1, m1 = hist[-1]
        c0, m0 = hist[j]
        key = f + "@cp"
        if key not in c1 or key not in c0 or "@axis" not in c1:
            return None
        ax = np.asarray(c1["@axis"], float) * (1.0 if f == "thumb" else -1.0)
        return float((c1[key] - c0[key]) @ ax), float((m1[key] - m0[key]) @ ax)

    @classmethod
    def _stopped_fingers(cls, hist, i0: int, fingers=("thumb", "index_finger"), min_cmd_m: float = 0.002,
                         ratio: float = 0.4) -> list[str] | None:
        """Contact fingers (a pinch: thumb, index; a posture's contact fingers) that stopped since step i0:
        the tip moved less than `ratio` of its commanded motion, or (contact postures) the contact point moved less
        than `ratio` of its commanded travel toward the opposing contacts. Sideways slip does not count toward
        closing. Return None when the command was too small to judge."""
        c1, m1 = hist[-1]
        out, told = [], False
        for f in fingers:
            # Extend the window until this finger has enough commanded travel to judge.
            for j in range(min(i0, len(hist) - 2), -1, -1):
                c0, m0 = hist[j]
                cm = float(np.linalg.norm(c1[f] - c0[f]))
                al = cls._along(hist, j, f)
                tip_ok = cm >= min_cmd_m
                cp_ok = al is not None and al[0] >= 0.75 * min_cmd_m
                if not (tip_ok or cp_ok):
                    continue
                told = True
                if (tip_ok and float(np.linalg.norm(m1[f] - m0[f])) < ratio * cm) or (cp_ok and al[1] < ratio * al[0]):
                    out.append(f)
                break
        return out if told else None

    @classmethod
    def _judged_fingers(cls, hist, i0: int, fingers, min_cmd_m: float = 0.002) -> list[str]:
        """The fingers `_stopped_fingers` can judge since step i0: commanded to move at least `min_cmd_m` (a finger
        commanded less cannot be told stopped from moving, so it neither counts as stopped nor as moving)."""
        c1, _ = hist[-1]

        def judged(f, j):
            al = cls._along(hist, j, f)
            return float(np.linalg.norm(c1[f] - hist[j][0][f])) >= min_cmd_m or (al is not None and al[0] >= 0.75 * min_cmd_m)
        return [f for f in fingers if any(judged(f, j) for j in range(min(i0, len(hist) - 2), -1, -1))]

    _FLEX = (0, 2, 3)   # a finger's main flexion joints among its four: thumb cmc_flex, mcp, ip; mcp_flex, pip, dip

    def _judge_finger_lags(self, jhist, track, travel_hits, k) -> dict[str, float]:
        """Update each tracked finger's stop state for closing step k (jhist[-1] against jhist[-2]).

        A step stops a finger by the lag rule when its main flexion joints lag the command by at least contact_lag_deg,
        the lag grew by at least contact_lag_grow_deg in the step, and the finger's measured joints followed less than
        contact_follow_share of the step's commanded joint motion (projected on it); by the travel rule when it is in
        `travel_hits` (moved less than stall_ratio of its commanded travel). A finger the step commands less than
        contact_lag_min_command_deg keeps its state. Returns each finger's flexion lag (deg), for the record."""
        cfg = self.cfg
        (c0, m0), (c1, m1) = jhist[-2], jhist[-1]
        row = {}
        for f, t in track.items():
            i = FINGERS.index(f) * 4
            fl = [i + j for j in self._FLEX]
            sl = slice(i, i + 4)
            lag1 = float(np.abs(c1[fl] - m1[fl]).max())
            lag0 = float(np.abs(c0[fl] - m0[fl]).max())
            dc, dm = c1[sl] - c0[sl], m1[sl] - m0[sl]
            commanded = float(np.abs(dc).max())
            follow = float(dm @ dc / (dc @ dc)) if commanded > 1e-9 else 1.0
            judged = commanded >= cfg.contact_lag_min_command_deg
            lag_hit = (judged and lag1 >= cfg.contact_lag_deg and lag1 - lag0 >= cfg.contact_lag_grow_deg
                       and follow < cfg.contact_follow_share)
            travel_hit = f in travel_hits
            t["idle"] = t["idle"] + 1 if float(np.abs(dm).max()) < cfg.contact_idle_deg else 0
            t["lag"] = lag1
            if lag_hit or travel_hit:
                if t["run"] == 0:
                    t["run_k"], t["rules"] = k, set()
                t["run"] += 1
                t["rules"] |= ({"lag"} if lag_hit else set()) | ({"travel"} if travel_hit else set())
                if t["run"] >= cfg.contact_confirm_steps and t["stop_k"] is None:
                    t["stop_k"], t["stop_rules"] = t["run_k"], set(t["rules"])
            elif judged:
                if t["run"] >= cfg.contact_confirm_steps:
                    t["moved_on"] = True
                t["run"], t["run_k"] = 0, None
            row[FINGER_SHORT[f]] = round(lag1, 1)
        return row

    def _finger_is_stopped(self, t, last_step: bool) -> bool:
        """A finger counts as stopped: contact_confirm_steps stopped steps in a row, or (nothing left to confirm with)
        one on the last step."""
        return t["run"] >= self.cfg.contact_confirm_steps or (last_step and t["run"] >= 1)

    def _rule_words(self, f, t) -> str:
        """Which rule stopped a finger, in words."""
        out = []
        if "lag" in t["rules"]:
            out.append(f"lag rule: its flexion joints {t['lag']:.1f} deg behind the command and the lag growing while the "
                       f"finger no longer followed")
        if "travel" in t["rules"]:
            out.append(f"travel rule: it moved less than {100 * self.cfg.stall_ratio:g}% of its commanded travel")
        return "; ".join(out)

    def _all_fingers_stopped(self, track, fingers, last_step: bool) -> dict[str, Any] | None:
        """The per-finger verdict for the hand: every one of `fingers` stopped (lag or travel rule); with more than two,
        a finger whose measured joints did not move in the last two steps counts with them (a hook's
        thumb stands still while the four fingers wrap; a quadpod finger the posture keeps still). None otherwise."""
        stopped = [f for f in fingers if self._finger_is_stopped(track[f], last_step)]
        if not stopped:
            return None
        idle = [f for f in fingers if f not in stopped and len(fingers) > 2 and track[f]["idle"] >= 2]
        if len(stopped) + len(idle) < len(fingers):
            return None
        word = lambda fs: ", ".join(FINGER_SHORT[f] for f in fs)  # noqa: E731
        parts = [f"{FINGER_SHORT[f]} ({self._rule_words(f, track[f])})" for f in stopped]
        how = "every closing finger stopped against something: " + "; ".join(parts)
        if idle:
            how += f"; {word(idle)} did not move in the last two steps and count with them"
        return {"from_step": max(track[f]["run_k"] for f in stopped), "how": how, "stopped": stopped, "idle": idle}

    def _ease_hook_hold(self, qv, idx, sgn, m, cur: float, lo_v: float, allowed: float) -> dict[str, float]:
        """A hook's eased hold: the largest value v <= cur (down to lo_v, steps of 0.005) at which no
        joint in `idx` is commanded more than `allowed` deg past its measured angle `m` (along its closing direction
        `sgn`), but never one at which a joint would be commanded behind its measured angle by more than
        hook_hold_no_open_deg (that would open it). `qv(v)` gives the joints (deg) at value v. Returns the chosen v and
        the largest lead (deg past measured) at cur and at v."""
        tol = self.cfg.hook_hold_no_open_deg

        def lead_under(v):
            d = (np.asarray(qv(v), float)[idx] - m[idx]) * sgn
            return float(d.max()), float((-d).max())
        lead0, _ = lead_under(cur)
        best, best_lead = cur, lead0
        if lead0 > allowed:
            for v in np.arange(cur - 0.005, lo_v - 1e-9, -0.005):
                lead, under = lead_under(float(v))
                if under > tol:
                    break
                best, best_lead = float(v), lead
                if lead <= allowed:
                    break
        return {"value": best, "lead_before_deg": lead0, "lead_after_deg": best_lead}

    def _closure_squeeze(self, side, posture, base, squeeze_mm, Q, hi) -> tuple[float, float]:
        """A hook's squeeze (its parameter is closure, not mm): the closure beyond `base` at which the closing fingers'
        tips are commanded squeeze_mm further along their closing path (the largest tip travel among them; at most the
        posture's closed end). Returns (closure, that largest tip travel in mm)."""
        hand = g._hand(side)
        fingers = self._closing_fingers(posture)
        t0 = hand.tips(np.radians(Q(base)))
        v, d = float(base), 0.0
        while v < hi - 1e-9:
            v2 = min(hi, v + 0.005)
            t = hand.tips(np.radians(Q(v2)))
            d2 = max(float(np.linalg.norm(t[f] - t0[f])) for f in fingers) * 1000
            if d2 >= squeeze_mm:
                # linear between the last two samples
                return (v + (v2 - v) * (squeeze_mm - d) / max(d2 - d, 1e-9), float(squeeze_mm))
            v, d = v2, d2
        return float(hi), d

    def _with_contact_points(self, side, posture, q_cmd, q_meas, tips_c, tips_m):
        """The fingertip dicts of a closing step with each contact finger's contact point (`<finger>@cp`, hand frame)
        added, and the command's grasp axis (`@axis`, thumb -> opposing contact points' centre)."""
        c, m = dict(tips_c), dict(tips_m)
        try:
            cc, cm_ = self.contacts_on(side, posture, q_cmd), self.contacts_on(side, posture, q_meas)
        except Exception:  # noqa: BLE001 - the tip rule alone then
            return c, m
        for f, pt in cc["points"].items():
            if f in cm_["points"]:
                c[f + "@cp"], m[f + "@cp"] = np.asarray(pt, float), np.asarray(cm_["points"][f], float)
        opp = [f for f in cc["points"] if f != "thumb"]
        if "thumb" in cc["points"] and opp:
            ax = np.mean([np.asarray(cc["points"][f], float) for f in opp], axis=0) - np.asarray(cc["points"]["thumb"], float)
            if np.linalg.norm(ax) > 1e-6:
                c["@axis"] = ax / np.linalg.norm(ax)
        return c, m

    def _fit_param(self, side, posture, q_deg, max_median_deg: float = 6.0) -> float | None:
        """The posture value whose joints are nearest these joints: the median over the closing fingers' joints (a
        finger set on its own does not decide it), sampled along the posture's range; None when the hand is not in
        this posture (median above max_median_deg) or the posture has no parameter.

        Among fits within `tie_deg` of the best median, choose the smallest mean error. In a hook, most joints
        can stay fixed while the thumb moves, leaving the median unchanged."""
        p = self.library.get(posture)
        if p.param is None:
            return None
        lo, hi = p.range(side)
        idx = [4 * FINGERS.index(f) + j for f in self._closing_fingers(posture) for j in range(4)]
        q = np.asarray(q_deg, float)
        rows = []
        for v in np.linspace(lo, hi, 121):
            d = np.abs(np.asarray(self.library.joints_deg(side, posture, v), float)[idx] - q[idx])
            rows.append((float(np.median(d)), float(np.mean(d)), float(v)))
        if not rows:
            return None
        tie_deg = 0.5
        m0 = min(r[0] for r in rows)
        best = min((r for r in rows if r[0] <= m0 + tie_deg), key=lambda r: r[1])
        return None if m0 > max_median_deg else round(best[2], 2)

    def _kept_finger_changes(self, side, posture, q_cmd, value, keep_deg: float = 3.0,
                             max_median_deg: float = 6.0) -> tuple[np.ndarray, dict, bool]:
        """(per-joint change kept through a closing, the same as words, whether the hand is in this posture at all):
        the joints whose command stands more than keep_deg off the posture's joints at `value` (set on their own by
        set_hand_joints / move_fingertip), when the hand is in this posture (the median closing joint within
        max_median_deg of it)."""
        offs = np.zeros(20)
        if value is None:
            return offs, {}, False
        try:
            d = np.asarray(q_cmd, float) - self.posture_joints(side, posture, value)
        except Exception:  # noqa: BLE001 - out of range etc.: nothing kept
            return offs, {}, False
        idx = [4 * FINGERS.index(f) + j for f in self._closing_fingers(posture) for j in range(4)]
        if float(np.median(np.abs(d[idx]))) > max_median_deg:
            return offs, {}, False
        keep = np.abs(d) > keep_deg
        offs[keep] = d[keep]
        nm = _joint_names(side)
        kept: dict[str, dict] = {}
        for i in np.flatnonzero(keep):
            f = FINGER_SHORT[FINGERS[i // 4]]
            kept.setdefault(f, {})[nm[i].split("_", 1)[-1]] = round(float(d[i]), 1)
        return offs, kept, True

    def _close_gen(self, side, posture, target, squeeze_mm=None, thumb=None):
        """The closing judgement as a generator: yields (hand joints deg, note) for each command and receives
        (ok, why, snapshot) back; returns the report."""
        p = self.library.get(posture)
        if p.param is None:
            return {"ok": False, "hand": side, "posture": posture, "steps": [],
                    "refused": f"`{posture}` is a fixed posture: it has no parameter to close along (use set_hand_shape, "
                               f"set_hand_joints or move_fingertip, or close_hand with a posture that has one). Nothing moved."}
        lo, hi = p.range(side)
        # a hook's thumb stage (past thumb_stage.from only the thumb moves): `target` applies to the
        # hooking fingers (0..from); the thumb's stage runs only with `thumb` true, after the fingers stopped or reached
        # their target. Hold the fingers where they stopped while the thumb moves.
        ts = p.thumb_stage_from() if p.param == "closure" else None
        thumb_on = bool(thumb) and ts is not None
        snap = self.backend.snapshot(with_images=False)
        # a contact posture's opening is measured between its contact surfaces (hand model), the same
        # quantity as its parameter; any other aperture posture would use the thumb-index fingertip distance
        contact_post = self.is_contact_posture(posture)
        cf = self.contact_fingers(posture)

        def ap(q_deg) -> float:
            return self.opening_mm(side, posture, q_deg) if contact_post else float(g._hand(side).gap(np.radians(q_deg)) * 1000)
        # the rig-tuned aperture thresholds in contact-opening mm (cfg.aperture_unit; fingertip mm otherwise)
        au = self.cfg.aperture_unit if contact_post else 1.0
        c_cmd = self.cfg.contact_command_mm * au
        # Use the held command as the default starting point. A spring-loaded object can hold the measured opening wider.
        last = self.state.posture.get(side)
        held = float(last[1]) if last and last[0] == posture and last[1] is not None else None
        q_cmd = self._hand_command(side, snap)
        held_how = "the posture's last command" if held is not None else None
        # After direct finger control, starting at the widest posture could drop a held object. Prefer the last command if most closing joints are still within 6 degrees,
        # else the value whose joints are nearest the command (median over the closing fingers' joints, so a finger set
        # on its own does not decide it), else one within 8 deg on every joint. The fingers set on their own keep
        # their change through the closing (below).
        before_direct = self.state.before_direct.get(side)
        if held is None and p.param != "aperture_mm" and before_direct and before_direct[0] == posture \
                and before_direct[1] is not None and self._kept_finger_changes(side, posture, q_cmd, before_direct[1])[2]:
            held, held_how = float(before_direct[1]), ("the posture's last command before the fingers were set directly "
                                                      "(set_hand_joints / move_fingertip)")
        if held is None and p.param != "aperture_mm":
            fit = self._fit_param(side, posture, q_cmd)
            if fit is not None:
                held, held_how = fit, ("fitted to the command (the fingers were set directly, so no posture value "
                                       "matches every joint; the value nearest most closing joints)")
        if held is None and p.param != "aperture_mm":
            inf = self.library.infer(side, q_cmd)
            if inf and inf[0] == posture and inf[1] is not None:
                held, held_how = float(inf[1]), "inferred from the command (every joint within 8 deg of the posture)"
        # start_from: tighter = the tighter of the
        # held command and the measured opening (never looser than the hand is told now); command; measured
        start_from = getattr(self, "_close_start_from", "tighter")
        asked_target = float(target)
        meas_inf = self.library.infer(side, snap.hand_deg[side]) if p.param != "aperture_mm" else None
        meas_val = float(meas_inf[1]) if meas_inf and meas_inf[0] == posture and meas_inf[1] is not None else None
        if meas_val is None and p.param != "aperture_mm":
            meas_val = self._fit_param(side, posture, snap.hand_deg[side])
        if p.param == "aperture_mm":
            meas_ap = min(max(ap(snap.hand_deg[side]), lo), hi)
            cmd_ap = ap(q_cmd)
            if held is None and cmd_ap < hi:
                held = cmd_ap
            cmd_start = min(max(min(held, cmd_ap) if held is not None else cmd_ap, lo), hi)
            start = {"tighter": min(meas_ap, cmd_start), "command": cmd_start, "measured": meas_ap}[start_from]
            target = max(lo, min(target, start))
        elif p.param == "diameter_mm":
            cmd_start = held if held is not None else hi
            start = {"tighter": cmd_start, "command": cmd_start,
                     "measured": meas_val if meas_val is not None else cmd_start}[start_from]
            target = max(lo, min(target, start))
            if self.object_diameter_for(side, posture) is None:
                self.set_object_diameter(side, posture, max(lo, float(target)))
        else:
            cmd_start = held if held is not None else lo
            start = {"tighter": cmd_start, "command": cmd_start,
                     "measured": meas_val if meas_val is not None else cmd_start}[start_from]
            target = min(hi, max(target, start))
        # a target outside the posture's range is clipped, and the report says so
        target_notes = []
        if p.param != "closure" and asked_target < lo - 1e-6:
            target_notes.append(f"target {asked_target:g} mm is below {posture}'s lower limit {lo:g} mm; closing to "
                                f"{lo:g} mm")
        if p.param == "closure" and asked_target > hi + 1e-6:
            target_notes.append(f"target {asked_target:g} is above {posture}'s upper limit {hi:g}; closing to {hi:g}")
        thumb_end = None
        if ts is not None:
            thumb_end = min(hi, asked_target) if asked_target > ts + 1e-6 else float(hi)
            if target > ts + 1e-6:
                target = max(ts, start)
                if thumb_on:
                    target_notes.append(f"target {asked_target:g} is past the thumb stage's start {ts:g}: the target "
                                        f"applies to the hooking fingers, which close to at most {ts:g}; with thumb true "
                                        f"the thumb stage then runs on to {thumb_end:g}")
                else:
                    target_notes.append(f"target {asked_target:g} is past the thumb stage's start {ts:g}: the hooking "
                                        f"fingers close to at most {ts:g} and the thumb stays waiting (thumb false or "
                                        f"null; a target past {ts:g} no longer moves the thumb by itself: thumb true runs "
                                        f"the thumb stage after the fingers)")
        elif thumb:
            target_notes.append(f"thumb true has no effect: {posture} has no separate thumb stage (its thumb closes with "
                                f"the other fingers)")
        # the fingers set on their own (set_hand_joints / move_fingertip) keep that change through the closing, on top
        # of the posture's own motion
        ref_v = (min(max(cmd_ap, lo), hi) if p.param == "aperture_mm" else held)
        # only changes made on THIS posture: a hand last commanded to another posture (e.g. open, then close_hand power)
        # is reshaped into this one as before
        last_post = last[0] if last else (before_direct[0] if before_direct else None)
        offs, kept, _ = (self._kept_finger_changes(side, posture, q_cmd, ref_v) if last_post in (None, posture)
                         else (np.zeros(20), {}, False))
        h_lim = g._hand(side)
        q_lo, q_hi = np.degrees(h_lim.lower), np.degrees(h_lim.upper)

        # Keep the hook's thumb at its previous stage value while the fingers close.
        thumb_v = self.stage_thumb_value(side, posture, held) if ts is not None else None

        def Q(v) -> np.ndarray:
            """The command for posture value v: the posture's joints plus the kept changes, within the joint limits (a
            hook's thumb at its stage value when it has one)."""
            q = np.asarray(self.library.joints_deg(side, posture, v), float)
            if thumb_v is not None:
                q = q.copy()
                q[:4] = np.asarray(self.library.joints_deg(side, posture, thumb_v), float)[:4]
            return np.clip(q + offs, q_lo, q_hi)

        def Qt(v) -> np.ndarray:
            """The thumb's four joints at posture value v (a hook's thumb stage), plus kept changes, within the limits."""
            return np.clip(np.asarray(self.library.joints_deg(side, posture, v), float)[:4] + offs[:4], q_lo[:4], q_hi[:4])

        def cmd_open(v, q) -> float:
            """The commanded opening (contact postures): the value itself, or with kept changes the opening of the
            command actually sent."""
            return ap(q) if kept and p.param == "aperture_mm" else v
        # where the closing starts from, as facts (the model sees held command and measured opening)
        nd = 2 if p.param == "closure" else 1
        before = {"held_command": None if held is None else round(float(held), nd),
                  **({"held_command_from": held_how} if held_how and held is not None else {}),
                  **({"measured_mm": round(ap(snap.hand_deg[side]), 1)} if p.param == "aperture_mm" else {}),
                  "start_command": round(float(start), nd), "start_from": start_from,
                  **({"start_note": "the measured joints are not this posture, so the closing starts from the command"}
                     if start_from == "measured" and p.param != "aperture_mm" and meas_val is None else {}),
                  **({"kept_finger_changes": kept,
                      "kept_note": "these joints were set apart from the posture (set_hand_joints / move_fingertip): "
                                   "the closing keeps each change on top of the posture's own motion (deg, command "
                                   "minus the posture's joints); set_hand_shape commands the posture's own angles"}
                     if kept else {})}
        # Only start_from="measured" can loosen the grip before closing. Report that release explicitly.
        known_cmd = p.param == "aperture_mm" or held is not None   # the hand's command is this posture's
        more_open = (lambda a, b: a < b - 0.01) if p.param == "closure" else (lambda a, b: a > b + 0.5)  # noqa: E731
        unit_w = "" if p.param == "closure" else " mm"
        if known_cmd and more_open(asked_target, cmd_start) and start_from != "measured":
            return {"ok": False, "hand": side, "posture": posture, "before_closing": before, "steps": [],
                    "refused": (f"target {asked_target:g}{unit_w} is more open than the command the hand holds in "
                                f"{posture} now ({cmd_start:.{nd}f}{unit_w}): close_hand only closes and never opens the "
                                f"hand first. To open use set_hand_shape; to re-close from the measured opening (the grip "
                                f"loosens first) use start_from \"measured\". Nothing moved.")}
        if known_cmd and more_open(start, cmd_start):
            before["released_first"] = (f"start_from measured: the command first opens from {cmd_start:.{nd}f} to the "
                                        f"measured {start:.{nd}f}{unit_w} (the grip loosens) and closes from there")
        self._close_offsets = getattr(self, "_close_offsets", {})
        self._close_offsets[side] = offs
        steps, contact, how = [], None, None
        prev_measure = ap(snap.hand_deg[side]) if p.param == "aperture_mm" else None
        prev_q = snap.hand_deg[side].copy()
        prev_cmd_q = Q(start)
        run, first = 0, None   # consecutive stopped steps, and the first of them
        # Track each finger separately, since only one side of a pinch may have stopped. Record measured and commanded tip positions from the initial state (hist[0]). Contact postures also include contact points (`<finger>@cp`) and the commanded grasp axis (`@axis`).
        hand = g._hand(side)

        def tips_of(q_c, q_m):
            c, m = hand.tips(np.radians(q_c)), hand.tips(np.radians(q_m))
            if contact_post:
                return self._with_contact_points(side, posture, q_c, q_m, c, m)
            return c, m
        hist = [tips_of(prev_cmd_q, snap.hand_deg[side])]
        jhist = [(np.asarray(prev_cmd_q, float).copy(), np.asarray(snap.hand_deg[side], float).copy())]  # joints, per step
        one_sided, finger_check, no_finger_stop = None, [], None
        per_finger = []   # Keep per-finger stall evidence alongside the whole-hand result.
        # Check the closing path at the current hand pose. Limit the target at the floor and warn below the table surface.
        floor = self._closing_floor(side, snap, posture, start, target, Q)
        before.update(floor["facts"])
        if floor.get("refuse"):
            return {"ok": False, "hand": side, "posture": posture, "before_closing": before, "steps": [],
                    "refused": floor["refuse"] + " Nothing moved."}
        if floor.get("target") is not None:
            target = floor["target"]
        extra_top: dict[str, Any] = {}
        if target_notes:
            extra_top["target_note"] = "; ".join(target_notes)
        if kept:
            # Include any direct joint adjustments in the predicted closing command.
            try:
                q_eff = Q(target)
                tip_k = float(g._hand(side).gap(np.radians(q_eff)) * 1000)
                tip_p = float(g._hand(side).gap(np.radians(np.asarray(self.library.joints_deg(side, posture, target),
                                                                      float))) * 1000)
                if contact_post:
                    extra_top["effective_target"] = (
                        f"closing to about {ap(q_eff):.1f} mm contact opening on the hand model: the posture's command at "
                        f"{target:.1f} mm plus the kept finger changes (thumb-index fingertip distance about {tip_k:.0f} "
                        f"mm; the posture's own joints there: {tip_p:.0f} mm)")
                else:
                    extra_top["effective_target"] = (
                        f"closing to {posture} {target:.{nd}f}{unit_w} plus the kept finger changes: thumb-index "
                        f"fingertip distance about {tip_k:.0f} mm on the hand model at that command (the posture's own "
                        f"joints there: {tip_p:.0f} mm)")
            except Exception:  # noqa: BLE001 - a fact only
                pass
        if p.param == "closure":
            n = self.cfg.close_steps
        else:
            # whole steps of at least close_step_mm (a remainder is spread over them); aperture postures: at least two
            # steps when both allow enough travel to confirm a stop.
            step_mm = self.cfg.close_step_mm * (au if p.param == "aperture_mm" else 1.0)
            n = min(self.cfg.max_close_steps, max(1, int(abs(start - target) // step_mm)))
            if p.param == "aperture_mm" and n < 2 and abs(start - target) / 2 >= c_cmd:
                n = 2
        n = max(1, n)
        # the commands, evenly spaced (a hook's fingers never close past its thumb stage's start: target is clipped to
        # it above, and the thumb stage runs on its own after them)
        cmds = [start + (target - start) * k / n for k in range(1, n + 1)]
        step_size = abs(start - target) / n
        sgn = 1.0 if target <= start else -1.0           # +1: closing lowers the parameter (opening, diameter)
        # the measured opening (contact postures) or the measured posture value (others), per step, for the plateau rule
        meas_v = [ap(snap.hand_deg[side]) if p.param == "aperture_mm"
                  else self._fit_param(side, posture, snap.hand_deg[side], max_median_deg=90.0)]
        plateau = None
        closing = self._closing_fingers(posture)
        # per finger, every step: the lag rule and the travel rule (see ActionConfig.contact_lag_deg)
        dec_fingers = tuple(cf) if contact_post else tuple(closing)
        if ts is not None:
            # a hook's thumb waits while the hooking fingers close (it moves only in the thumb stage): it is not judged
            dec_fingers = tuple(f for f in dec_fingers if f != "thumb") or dec_fingers
        track = {f: {"run": 0, "run_k": None, "rules": set(), "stop_k": None, "stop_rules": set(), "moved_on": False,
                     "idle": 0, "lag": 0.0} for f in dict.fromkeys(tuple(closing) + dec_fingers)}
        step_vals = [(float(start), meas_v[0])]           # (command, measured posture value) per step; [0] = before
        if thumb_v is None:
            self.state.thumb_stage.pop(side, None)        # this closing commands the posture's own thumb
        lag_contact = None                                # how the per-finger rule decided, when it did
        for k in range(1, n + 1):
            cmd = cmds[k - 1]
            q = Q(cmd)
            ok, why, snap = yield (q, f"close {posture} {cmd:.2f}")
            if not ok:
                # Preserve the table check and starting state if the backend refuses a step.
                return {"ok": False, "hand": side, "posture": posture, **extra_top, "before_closing": before,
                        "refused": why + (f" (refused at command {cmd:.{nd}f}; the hand holds the command before it)"
                                          if k > 1 else " (at the first closing step; nothing moved)"),
                        "steps": steps, "safety_stop": self.state.safety_stopped,
                        **({"warning": before["table_warning"]} if before.get("table_warning") else {})}
            if p.param == "aperture_mm":
                jhist.append((np.asarray(q, float).copy(), np.asarray(snap.hand_deg[side], float).copy()))
                m = ap(snap.hand_deg[side])
                c_open = cmd_open(cmd, q)
                steps.append({"command_mm": round(cmd, 1), "measured_mm": round(m, 1)})
                closed_cmd = (start + (target - start) * (k - 1) / n) - cmd
                stall = (prev_measure - m < self.cfg.contact_progress_mm * au and closed_cmd >= c_cmd
                         and m - c_open > c_cmd)
                run, first = (run + 1, first if run else m) if stall else (0, None)
                hist.append(tips_of(q, snap.hand_deg[side]))
                steps[-1]["fingertips_mm"] = self._tip_travel(hist, posture)
                if contact_post:
                    # Check each finger over the last two steps. The opening may keep shrinking even after one finger stops.
                    per_finger.append({"command": round(start + (target - start) * max(1, k - 1) / n, 1),  # window's first
                                       "stopped": self._stopped_fingers(hist, max(0, len(hist) - 3),
                                                                        fingers=self._closing_fingers(posture)) or []})
                if run >= self.cfg.contact_confirm_steps or (stall and k == n and m - c_open > self.cfg.contact_last_step_gap_mm * au):
                    # Exclude free travel before the stall when judging the contact window.
                    i_w = max(0, len(hist) - 1 - run)
                    stopped = self._stopped_fingers(hist, i_w, fingers=cf) if contact_post else None
                    judged = self._judged_fingers(hist, i_w, cf) if contact_post else list(cf)
                    finger_check.append({"command_mm": round(cmd, 1), "stopped": stopped, "judged": judged})
                    if stopped is not None and 0 < len(stopped) < len(judged):
                        # some contact fingers are on something, the others still close freely: keep closing (it may
                        # push the object onto the free fingers, which then hold it too)
                        one_sided, run, first = sorted(stopped), 0, None
                    elif stopped == []:
                        # Both tips may slide past an edge at constant separation. Continue closing if neither finger stopped.
                        no_finger_stop, run, first = round(m, 1), 0, None
                    else:
                        contact, how = first, (None if stopped else
                                               "the opening stopped shrinking; the fingertips were commanded too little "
                                               "to tell which finger stopped")
                meas_v.append(m)
                if contact is None and len(meas_v) >= 3 and closed_cmd >= c_cmd:
                    w = meas_v[-3:]
                    # only when the standing opening says the fingers press on something: at least one contact finger
                    # stopped, and every contact finger was commanded to move in the window (a finger the posture
                    # keeps still can account for a constant opening).
                    sf = self._stopped_fingers(hist, max(0, len(hist) - 3), fingers=cf) if contact_post else None
                    c_w, c_n = hist[max(0, len(hist) - 3)][0], hist[-1][0]
                    jf = [f for f in cf if float(np.linalg.norm(c_n[f] - c_w[f])) >= 0.001]   # commanded in the window
                    pressing = not contact_post or (sf is not None and len(sf) > 0 and set(jf) == set(cf))
                    if pressing and max(w) - min(w) < self.cfg.plateau_mm and m - c_open > step_size:
                        # A persistent plateau wider than commanded indicates a blocked grasp, even if the pads creep slightly.
                        contact, plateau = w[0], {"measured": [round(x, 1) for x in w], "command": round(c_open, 1)}
                        how = (f"the opening stood at {' -> '.join(f'{x:.1f}' for x in w)} mm over the last two steps while "
                               f"the command closed on to {c_open:.1f} mm: the fingers are held by what is between them, so "
                               f"all closing fingers count as stopped (each finger's own motion is in finger_stops)")
                last_gap = m - c_open
                prev_measure = m
            else:
                # Command-to-command step vs measured-to-measured motion (a steady lag cancels out).
                hist.append(tips_of(q, snap.hand_deg[side]))
                commanded = float(np.abs(q - prev_cmd_q).max())
                moved = float(np.abs(snap.hand_deg[side] - prev_q).max())
                steps.append({"command": round(cmd, 2), "commanded_joint_step_deg": round(commanded, 1),
                              "max_joint_motion_deg": round(moved, 1)})
                jhist.append((np.asarray(q, float).copy(), np.asarray(snap.hand_deg[side], float).copy()))
                stopped = []
                for i, f in enumerate(FINGERS):
                    # per finger, over the shortest recent window in which it was commanded at least
                    # stall_min_command_deg (power moves a finger 1-3 deg a step)
                    sl = slice(i * 4, i * 4 + 4)
                    for j in range(len(jhist) - 2, -1, -1):
                        c = float(np.abs(jhist[-1][0][sl] - jhist[j][0][sl]).max())
                        if c >= self.cfg.stall_min_command_deg:
                            if float(np.abs(jhist[-1][1][sl] - jhist[j][1][sl]).max()) < self.cfg.stall_ratio * c:
                                stopped.append(f)
                            break
                # Also check fingertip travel. A joint may still turn when its fingertip is blocked. Compare the last two steps against stall_ratio when commanded travel reaches 2 mm. Skip the first step to allow for steady lag.
                if len(hist) >= 3:
                    for f in self._stopped_fingers(hist[1:], max(0, len(hist) - 4), fingers=tuple(closing),
                                                   ratio=self.cfg.stall_ratio) or []:
                        if f not in stopped:
                            stopped.append(f)
                steps[-1]["fingertips_mm"] = self._tip_travel(hist, posture)
                per_finger.append({"command": round(cmd, 2), "stopped": stopped})
                stall = commanded >= self.cfg.stall_min_command_deg and moved < self.cfg.stall_ratio * commanded
                run, first = (run + 1, first if run else cmd) if stall else (0, None)
                if run >= self.cfg.contact_confirm_steps or (stall and k == n):
                    contact = first
                mv = self._fit_param(side, posture, snap.hand_deg[side], max_median_deg=90.0)
                meas_v.append(mv)
                steps[-1]["measured_value"] = None if mv is None else round(mv, nd)
                w = meas_v[-3:]
                if contact is None and len(w) == 3 and None not in w and \
                        max(w) - min(w) < self.cfg.plateau_share * step_size and (mv - cmd) * sgn > step_size:
                    # A wrap that plateaus well short of its command counts as stopped.
                    contact, plateau = w[0], {"measured": [round(x, nd) for x in w], "command": round(cmd, nd)}
                    how = (f"the hand's measured {p.param.replace('_', ' ')} (the posture value nearest the measured "
                           f"joints) stood at {' -> '.join(f'{x:.{nd}f}' for x in w)} over the last two steps while the "
                           f"command closed on to {cmd:.{nd}f}: held by the object, all closing fingers count as stopped")
                prev_q = snap.hand_deg[side].copy()
                prev_cmd_q = q
            # the travel rule's verdict for this step (aperture: tips / contact points over the last two steps, as the
            # per-finger rows above; others: the joint windows above), then the lag rule, per finger
            ratio_hits = (set(self._stopped_fingers(hist, max(0, len(hist) - 3), fingers=tuple(track)) or [])
                          if p.param == "aperture_mm" else set(stopped))
            step_vals.append((float(cmd), meas_v[-1]))
            lag_row = self._judge_finger_lags(jhist, track, ratio_hits, k)
            if per_finger:
                per_finger[-1]["lag_deg"] = lag_row
            if contact is None:
                lag_contact = self._all_fingers_stopped(track, dec_fingers, k == n)
                if lag_contact is not None:
                    ks = lag_contact["from_step"]
                    contact = step_vals[ks][1] if p.param == "aperture_mm" and step_vals[ks][1] is not None \
                        else step_vals[ks][0]
                    how = lag_contact["how"]
            self.state.posture[side] = (posture, cmd)
            if contact is not None:
                break
        backed_off = None
        still_one_sided = one_sided is not None and contact is None and \
            set(self._stopped_fingers(hist, max(0, len(hist) - 3), fingers=cf) or one_sided) == set(one_sided)
        late_stopped = (self._stopped_fingers(hist, max(0, len(hist) - 3), fingers=cf) if contact_post and len(hist) > 1
                        else None)
        late_judged = (self._judged_fingers(hist, max(0, len(hist) - 3), cf) if contact_post and len(hist) > 1
                       else list(cf))
        # All active contact fingers may stop before the opening meets the two-step plateau rule.
        all_late = bool(contact_post and late_stopped and late_judged and set(late_stopped) >= set(late_judged))
        if contact is None and p.param == "aperture_mm" and steps and not still_one_sided and (
                (last_gap > self.cfg.stopped_short_mm * au and (late_stopped is None or set(late_stopped) >= set(late_judged)))
                or (all_late and last_gap > c_cmd)):
            # Never saw a stop, yet the fingers ended far wider than commanded: they are on something.
            # Bring the command back to one normal stop's depth inside, not the whole remaining range.
            contact, how = ap(snap.hand_deg[side]), (
                f"no stop was seen during the closing, but the fingers ended {last_gap:.0f} mm wider than commanded"
                + (f" and {', '.join(f.replace('_finger', '') for f in late_stopped)} all stopped following in the last "
                   f"steps" if all_late else ""))
            cmd = max(lo, contact - c_cmd)
            ok, why, snap = yield (Q(cmd), f"hold {posture} {cmd:.2f}")
            backed_off = {"command": round(cmd, 1), "ok": ok, **({"refused": why} if not ok else {})}
            if ok:
                self.state.posture[side] = (posture, cmd)
        squeezed = None
        if squeeze_mm and contact is None:
            # say why nothing more happened
            squeezed = {"done": False, "why": "not every closing finger stopped against something, so the hand holds "
                                              "the target command instead"}
        # where the closing stopped advancing, before any squeeze: the command and the measured posture value
        stop_cmd = self.state.posture[side][1] if self.state.posture.get(side) else None
        stop_meas = (ap(snap.hand_deg[side]) if p.param == "aperture_mm"
                     else self._fit_param(side, posture, snap.hand_deg[side], max_median_deg=90.0))
        if contact is not None and squeeze_mm:
            # Apply squeeze_mm beyond the held command. A spring can keep the measured opening wider. For hooks, convert tip travel along the closing path back to closure units.
            cur = self.state.posture[side][1]
            base = float(cur) if cur is not None else float(contact)
            asked = float(np.clip(float(squeeze_mm), 0.0, self.cfg.max_squeeze_mm))
            if p.param == "closure":
                # Cap finger travel at the start of the hook's thumb stage.
                f_end = float(ts) if ts is not None else float(hi)
                want, tip_mm = self._closure_squeeze(side, posture, base, asked, Q, f_end)
                want = min(want, max(f_end, base))
                closer, end, at_end = want > base + 0.005, f_end, want >= f_end - 1e-6
            else:
                want, tip_mm = max(lo, base - asked), None
                closer, end, at_end = want < base - 0.1, lo, want <= lo + 1e-6 and base - asked < lo
            if closer:
                q_pre = np.asarray(snap.hand_deg[side], float).copy()   # not `before`: that is before_closing
                ap0 = ap(snap.hand_deg[side]) if p.param == "aperture_mm" else None
                ok, why, snap = yield (Q(want), f"squeeze {posture} {want:.{nd}f}")
                q_post = np.asarray(snap.hand_deg[side], float)
                # what really happened, not only the command
                moved = {FINGER_SHORT[f]: round(float(np.abs(q_post[4 * FINGERS.index(f):4 * FINGERS.index(f) + 4]
                                                           - q_pre[4 * FINGERS.index(f):4 * FINGERS.index(f) + 4]).max()), 1)
                         for f in self._closing_fingers(posture)}
                squeezed = {"done": ok, "from_command": round(base, nd), "asked_mm": round(asked, 1),
                            "command": round(want, nd),
                            **({"fingertip_travel_mm": round(tip_mm, 1),
                                "closure_note": "a hook's parameter is closure: squeeze_mm became the closure at which "
                                                "the closing fingertips are commanded that many mm further along their "
                                                "closing path (the largest tip travel among them)"}
                               if tip_mm is not None else {}),
                            **({"note": (f"the command stops at the end of the hooking fingers' stage {end:g} (the "
                                         f"thumb has its own stage: thumb true)" if ts is not None else
                                         f"the command stops at this posture's closed end {end:g}")}
                               if at_end else {}),
                            **({"measured_opening_mm": [round(ap0, 1), round(ap(snap.hand_deg[side]), 1)],
                                "measured_closed_mm": round(ap0 - ap(snap.hand_deg[side]), 1)} if ap0 is not None else {}),
                            "fingers_moved_deg": moved, **({"refused": why} if not ok else {})}
                if ok:
                    self.state.posture[side] = (posture, want)
            else:
                squeezed = {"done": False, "from_command": round(base, nd), "asked_mm": round(asked, 1),
                            "why": (f"the hooking fingers' command is already at the end of their stage {end:g} (the "
                                    f"thumb has its own stage: thumb true)" if ts is not None else
                                    f"the command is already at this posture's closed end {end:g}")}
        # A hook's hold, eased: wherever the fingers' closing ended (stopped, or at the target), their
        # command is brought to no more than hook_hold_lead_deg past where they measure (plus the squeeze asked), still
        # past it on every joint: they keep pressing the same way, only less (nothing opens, nothing moves back)
        hold_eased = None
        cur_hold = self.state.posture[side][1] if self.state.posture.get(side) else None
        if p.param == "closure" and steps and cur_hold is not None:
            f_end = float(ts) if ts is not None else float(hi)
            idx_f = [FINGERS.index(f) * 4 + j for f in dec_fingers if f != "thumb" for j in range(4)]
            d_f = (np.asarray(Q(f_end), float) - np.asarray(Q(lo), float))[idx_f]
            keep = np.abs(d_f) >= 1.0
            idx_f, sgn_f = list(np.asarray(idx_f)[keep]), np.sign(d_f[keep])
            extra = 0.0
            if squeezed and squeezed.get("done"):
                extra = max(0.0, float(((np.asarray(Q(float(squeezed["command"])), float)
                                         - np.asarray(Q(float(squeezed["from_command"])), float))[idx_f] * sgn_f).max()))
            if idx_f:
                m_now = np.asarray(snap.hand_deg[side], float)
                e = self._ease_hook_hold(Q, idx_f, sgn_f, m_now, float(cur_hold), float(lo),
                                         self.cfg.hook_hold_lead_deg + extra)
                if e["value"] < float(cur_hold) - 0.004:
                    ok_e, why_e, snap = yield (Q(e["value"]), f"ease hold {posture} {e['value']:.3f}")
                    hold_eased = {"from_command": round(float(cur_hold), 3), "to_command": round(e["value"], 3),
                                  "most_past_measured_deg": [round(e["lead_before_deg"], 1), round(e["lead_after_deg"], 1)],
                                  "done": bool(ok_e), **({"refused": why_e} if not ok_e else {}),
                                  "note": (f"the hooking fingers' command was eased toward "
                                           f"{self.cfg.hook_hold_lead_deg + extra:g} deg past where each joint measures; "
                                           f"the most any joint now stands past is {e['lead_after_deg']:.0f} deg (easing "
                                           f"further would have put a joint behind where it measures). Still past it on "
                                           f"every joint: they keep pressing the same way, only less; nothing opened or "
                                           f"moved back")}
                    if ok_e:
                        self.state.posture[side] = (posture, e["value"])
        # When thumb is enabled, keep the hooking fingers at their final command, including any squeeze. Advance the thumb alone from the start of its stage. Check all four joints for growing lag and insufficient travel. Hold at the detected stop, then apply any requested squeeze along the thumb path.
        thumb_stage_rep = None
        hold_now = self.state.posture[side][1] if self.state.posture.get(side) else None
        if thumb_v is not None and hold_now is not None:
            # the thumb stays where an earlier thumb stage left it while the fingers closed: the record follows them
            self.state.thumb_stage[side] = (posture, float(hold_now), float(thumb_v))
        t_from = None if ts is None or hold_now is None else max(float(ts), float(hold_now),
                                                                    float(thumb_v) if thumb_v is not None else 0.0)
        if thumb_on and t_from is not None and thumb_end is not None and thumb_end <= t_from + 1e-6:
            thumb_stage_rep = {"done": False, "fingers_held_at": round(float(hold_now), nd),
                               "thumb_from": round(t_from, nd), "asked_to": round(float(thumb_end), nd),
                               "thumb_stopped_at": None, "steps": [],
                               "note": "the thumb is already commanded to the end of its stage; nothing more to run"}
        elif thumb_on and t_from is not None:
            q_fix = np.asarray(Q(float(hold_now)), float).copy()
            v_end = float(thumb_end)

            def q_stage(v, _q=q_fix):
                q = _q.copy()
                q[:4] = Qt(v)
                return q
            # the table, as for the fingers' closing: where the thumb's stage takes the lowest finger
            # part, refused when it starts below the floor, limited to before the floor
            t_floor = self._closing_floor(side, snap, posture, t_from, v_end, q_stage)
            if "target" in t_floor:
                v_end = min(v_end, float(t_floor["target"]))
            n_t = max(2, int(round((v_end - t_from) / self.cfg.thumb_stage_step)))
            vals = [float(v) for v in np.linspace(t_from, v_end, n_t + 1)[1:]]
            prev_c = q_fix[:4].copy()
            prev_m = np.asarray(snap.hand_deg[side], float)[:4].copy()
            t_rows, t_run, t_first, t_stop, t_ok, t_why, v_prev = [], 0, None, None, True, "", t_from
            if "refuse" in t_floor:                            # nothing is sent
                vals, t_ok, t_why = [], False, t_floor["refuse"]
            # Include abduction because the thumb can stall sideways while flexion still follows.
            flex = [0, 1, 2, 3]                                # cmc_flex, cmc_abd, mcp, ip
            lag_prev = float(np.abs(prev_c - prev_m)[flex].max())
            v_sent = None                                      # the last thumb stage value commanded
            for v in vals:
                qc = q_fix.copy()
                qc[:4] = Qt(v)
                t_ok, t_why, snap = yield (qc, f"thumb stage {posture} {v:.2f} (fingers held at {float(hold_now):.2f})")
                if not t_ok:
                    break
                v_sent = v
                m = np.asarray(snap.hand_deg[side], float)[:4]
                dc, dm = qc[:4] - prev_c, m - prev_m
                commanded = float(np.abs(dc).max())
                moved = float(np.abs(dm).max())
                lag = float(np.abs(qc[:4] - m)[flex].max())
                follow = float(dm @ dc / (dc @ dc)) if float(dc @ dc) > 1e-9 else 1.0
                # the fingers' lag rule, the lag growth included (a free thumb lags 5-8 deg)
                lag_hit = (lag >= self.cfg.contact_lag_deg and lag - lag_prev >= self.cfg.contact_lag_grow_deg
                           and follow < self.cfg.contact_follow_share)
                travel_hit = moved < self.cfg.stall_ratio * commanded
                hit = commanded >= self.cfg.contact_lag_min_command_deg and (lag_hit or travel_hit)
                lag_prev = lag
                t_run, t_first = (t_run + 1, t_first if t_run else v) if hit else (0, None)
                t_rows.append({"command": round(v, nd), "thumb_lag_deg": round(lag, 1),
                               "thumb_followed_share": round(follow, 2), "stopped_this_step": bool(hit)})
                prev_c, prev_m, v_prev = qc[:4].copy(), m.copy(), v
                if t_run >= self.cfg.contact_confirm_steps:
                    t_stop = v                    # held at the command of the step that confirmed the stop
                    break
            t_squeeze = None
            if t_ok and t_stop is not None and squeeze_mm:
                # as the fingers -- held where the stop was confirmed (no backing off); squeeze only if
                # the model asks (squeeze_mm: the thumb tip that many mm further along the stage, at most to its end)
                hand_t = g._hand(side)

                def thumb_tip(v):
                    q = np.asarray(Q(v), float).copy()
                    q[:4] = Qt(v)
                    return np.asarray(hand_t.tips(np.radians(q))["thumb"], float)
                want_mm = float(np.clip(float(squeeze_mm), 0.0, self.cfg.max_squeeze_mm))
                p0, v_hold = thumb_tip(float(t_stop)), float(t_stop)
                for v in np.linspace(float(t_stop), v_end, 41)[1:]:
                    v_hold = float(v)
                    if float(np.linalg.norm(thumb_tip(v) - p0)) * 1000 >= want_mm:
                        break
                if v_hold > float(t_stop) + 1e-6:
                    qh = q_fix.copy()
                    qh[:4] = Qt(v_hold)
                    t_ok, t_why, snap = yield (qh, f"thumb squeeze {posture} {v_hold:.2f}")
                    if t_ok:
                        v_sent = v_hold
                t_squeeze = {"asked_mm": round(want_mm, 1), "to": round(v_hold, nd),
                             "travel_mm": round(float(np.linalg.norm(thumb_tip(v_hold) - p0)) * 1000, 1),
                             **({"done": bool(t_ok)} if v_hold > float(t_stop) + 1e-6 else
                                {"done": False, "why": "the thumb is already at the end of its stage"})}
            t_eased, t_q_eased = None, None
            if t_ok and v_sent is not None and float(v_sent) > t_from + 1e-6:
                # the thumb's hold eased the same way: at most hook_hold_lead_deg (+ its squeeze) past
                # where its joints measure, never behind them
                d_t = np.asarray(Qt(v_end), float) - np.asarray(Qt(t_from), float)
                idx_t = [j for j in range(4) if abs(d_t[j]) >= 1.0]
                sgn_t = np.sign(d_t[idx_t])
                extra_t = 0.0
                if t_squeeze and t_squeeze.get("done") and t_stop is not None:
                    extra_t = max(0.0, float(((np.asarray(Qt(float(t_squeeze["to"])), float)
                                               - np.asarray(Qt(float(t_stop)), float))[idx_t] * sgn_t).max()))
                if idx_t:
                    # Ease each joint independently. Only reduce commands that exceed the measured angle plus the allowance, so a joint already ahead of its command keeps its grip.
                    allowed_t = self.cfg.hook_hold_lead_deg + extra_t
                    m4 = np.asarray(snap.hand_deg[side], float)[:4]
                    q4 = np.asarray(Qt(float(v_sent)), float).copy()
                    q4_from = q4.copy()
                    for j, s_j in zip(idx_t, sgn_t):
                        if (q4[j] - m4[j]) * s_j > allowed_t:
                            q4[j] = m4[j] + s_j * allowed_t
                    if np.abs(q4 - q4_from).max() > 0.5:
                        qe = q_fix.copy()
                        qe[:4] = q4
                        ok_t, why_t, snap = yield (qe, f"ease thumb hold {posture}")
                        names = ("cmc_flex", "cmc_abd", "mcp", "ip")
                        t_eased = {"joints_deg": {names[j]: [round(float(q4_from[j]), 1), round(float(q4[j]), 1)]
                                                  for j in range(4) if abs(q4[j] - q4_from[j]) > 0.5},
                                   "most_past_measured_deg": [round(float(((q4_from - m4)[idx_t] * sgn_t).max()), 1),
                                                              round(float(((q4 - m4)[idx_t] * sgn_t).max()), 1)],
                                   "done": bool(ok_t), **({"refused": why_t} if not ok_t else {}),
                                   "note": (f"the thumb joints more than {allowed_t:g} deg past where they measure were "
                                            f"brought to that; the others keep their command (nothing opens)")}
                        if ok_t:
                            t_q_eased = q4.copy()
            if v_sent is not None:
                # Keep both stage values for later closes and reports.
                self.state.thumb_stage[side] = (posture, float(hold_now), float(v_sent))
                thumb_v = float(v_sent)
            t_held = ([round(float(x), 1) for x in (t_q_eased if t_q_eased is not None else Qt(v_sent))]
                      if v_sent is not None else None)
            thumb_stage_rep = {
                "done": bool(t_ok), "fingers_held_at": round(float(hold_now), nd),
                "thumb_from": round(t_from, nd), "asked_to": round(v_end, nd),
                "before_thumb_stage": t_floor["facts"],
                "thumb_stopped_at": None if t_first is None or t_stop is None else round(float(t_first), nd),
                **({"thumb_stop_confirmed_at": round(float(t_stop), nd)} if t_stop is not None else {}),
                **({"thumb_command": round(float(v_sent), nd), "thumb_held_command_deg": t_held} if t_held else {}),
                **({"thumb_squeeze": t_squeeze} if t_squeeze else {}),
                **({"thumb_hold_eased": t_eased} if t_eased else {}),
                "thumb_measured_deg": [round(float(x), 1) for x in np.asarray(snap.hand_deg[side], float)[:4]],
                "steps": t_rows, **({"refused": t_why} if not t_ok else {}),
                "note": (("the hooking fingers stopped against something" if contact is not None else
                          "the hooking fingers reached their target without all stopping") +
                         ", so they hold their command and only the thumb followed its stage (thumb true); " +
                         ("it stopped against something (the fingers or the object): it is held at the command of the "
                          "step that confirmed the stop (thumb_stop_confirmed_at; the stop began at thumb_stopped_at), "
                          "squeezed further only with squeeze_mm" if t_stop is not None else
                          "it ran the whole stage without being stopped"))}
        tip_final = g.aperture_mm(snap, side)
        final = ap(snap.hand_deg[side]) if p.param == "aperture_mm" else tip_final
        hold = self.state.posture[side][1]

        def fmt(v) -> str:
            return "unknown (the measured joints match no value of this posture)" if v is None else f"{float(v):.{nd}f}{unit_w}"
        # one line: where the closing stopped advancing, what the squeeze did, what the hand holds
        if contact is None:
            summary = (f"no stop: the closing ran to command {fmt(stop_cmd)} (measured {fmt(stop_meas)}); "
                       f"holding {fmt(hold)}")
        else:
            summary = f"stopped at command {fmt(stop_cmd)} (measured {fmt(stop_meas)})"
            if backed_off:
                summary += " after bringing the command back from the target"
            if squeezed and squeezed.get("done"):
                summary += f", squeezed to {fmt(squeezed['command'])}"
            elif squeezed:
                summary += f", squeeze not done ({squeezed.get('why') or squeezed.get('refused')})"
            else:
                summary += ", no squeeze asked"
            summary += f", holding {fmt(hold)}"
        if hold_eased and hold_eased.get("done"):
            summary += (f" (eased from {hold_eased['from_command']:.{nd}f}: at most "
                        f"{hold_eased['most_past_measured_deg'][1]:.0f} deg past where the fingers measure, still pressing)")
        if thumb_stage_rep is not None:
            ts_w = thumb_stage_rep
            summary += ("; thumb stage: " + (f"the thumb stopped at {ts_w['thumb_stopped_at']:.{nd}f}, holding "
                                             f"{ts_w.get('thumb_command', ts_w['thumb_stopped_at']):.{nd}f}"
                                             if ts_w["thumb_stopped_at"] is not None else
                                             f"the thumb was already at {ts_w['thumb_from']:.{nd}f}, nothing more to run"
                                             if not ts_w.get("steps") else
                                             f"the thumb ran to {ts_w['asked_to']:.{nd}f} without being stopped")
                        + ("" if ts_w["done"] or not ts_w.get("refused") else f" (stopped: {ts_w.get('refused')})"))
        elif ts is not None:
            summary += "; the thumb waited (thumb stage not run" + ("" if thumb_on else ": thumb false or null") + ")"
        hint = None
        if contact is not None and contact_post and final < 2.0:
            hint = (f"the contact surfaces are about {final:.1f} mm apart on the hand model: the fingers may be touching "
                    f"each other with nothing (or only something very thin) between them")
        finger_stops = {}
        if steps:
            # Report the stopping rule for each finger. Count a stop after contact_confirm_steps consecutive detections or on the final step.
            unit = " mm" if p.param in ("aperture_mm", "diameter_mm") else ""
            short = lambda f: f.replace("_finger", "").replace("_", " ")  # noqa: E731
            q_hold = None if hold is None else Q(hold)
            counted_idle = set(lag_contact["idle"]) if lag_contact else set()

            def lag_of(f):
                if q_hold is None:
                    return None
                i = FINGERS.index(f) * 4
                return float(np.abs(np.asarray(snap.hand_deg[side], float)[i:i + 4] - q_hold[i:i + 4]).max())

            def at(k):
                return f"{step_vals[k][0]:.{nd}f}{unit}"
            for f in closing:
                t = track[f]
                if ts is not None and f == "thumb":
                    # a hook's thumb is not part of the fingers' closing: it waits, or runs its own stage (thumb true)
                    tsr = thumb_stage_rep
                    if tsr is None or not tsr.get("steps"):
                        finger_stops["thumb"] = ("waited: a hook's thumb stays where it is while the hooking fingers "
                                                 "close" + ("" if thumb_on else " (thumb false or null; thumb true runs "
                                                                                 "its stage after the fingers)"))
                    elif tsr.get("thumb_stopped_at") is not None:
                        finger_stops["thumb"] = (f"thumb stage: stopped against something at {tsr['thumb_stopped_at']:.2f} "
                                                 f"(see thumb_stage)")
                    else:
                        finger_stops["thumb"] = f"thumb stage: ran to {tsr['asked_to']:.2f} without being stopped"
                    continue
                if self._finger_is_stopped(t, True):          # one stopped step at the end counts (as before)
                    finger_stops[short(f)] = (f"stopped against something from command {at(t['run_k'])} on "
                                              f"({self._rule_words(f, t)})")
                elif t["stop_k"] is not None:
                    finger_stops[short(f)] = f"stopped against something at command {at(t['stop_k'])}, then moved on again"
                elif f in counted_idle:
                    finger_stops[short(f)] = ("did not move in the last two steps (counted with the stopped fingers)"
                                              + (f"; {lag_of(f):.1f} deg short of its command" if lag_of(f) is not None
                                                 else ""))
                else:
                    finger_stops[short(f)] = "kept moving" + (f" (ends {lag_of(f):.1f} deg short of its command)"
                                                              if lag_of(f) is not None else "")
            held = [f for f, v in finger_stops.items() if v.startswith("stopped")]
            free_f = [f for f, v in finger_stops.items() if v.startswith("kept moving")]
            if held and free_f and not plateau:      # added to (not replacing) a warning above
                hint = "; ".join(x for x in (hint, f"{', '.join(held)} stopped against something; "
                                                   f"{', '.join(free_f)} kept moving") if x)
        if before.get("table_warning"):
            hint = "; ".join(x for x in (before["table_warning"], hint) if x)
        cf_words = [f.replace("_finger", "").replace("_", " ") for f in cf]
        if contact is None and no_finger_stop is not None and \
                not any(finger_stops.get(w, "").startswith("stopped") for w in cf_words):
            hint = (f"the opening stopped shrinking at {no_finger_stop} mm while {', '.join(cf_words)} all kept moving "
                    f"(none stopped): the fingers moved together, not onto something between them")
        light = {}
        if contact is None and p.param != "aperture_mm" and len(jhist) > 2:
            # A wrap can make light contact without stalling. Compare the final lag with the largest lag during free closing.
            for f in self._closing_fingers(posture):
                i = FINGERS.index(f) * 4
                lags = [float(np.abs(cq[i:i + 4] - mq[i:i + 4]).max()) for cq, mq in jhist[1:]]
                if lags and lags[-1] - min(lags) >= 1.5:
                    light[FINGER_SHORT[f]] = (f"{lags[-1]:.1f} deg short of its command at the end, {min(lags):.1f} at "
                                              f"its least during the closing")
        d_obj = self.object_diameter_for(side, posture) if p.param == "diameter_mm" else None
        wrap_note = None
        if contact is None and p.param == "diameter_mm" and d_obj is not None and hold is not None and hold >= d_obj - 2.0:
            wrap_note = (f"the closing ended at {hold:g} mm, the object's diameter as given ({d_obj:g} mm): the fingers of a "
                         f"wrap closed to the object's own diameter come just onto its surface (on the hand model; the "
                         f"gloves and the measurement add a few mm), so none is held back enough to be judged stopped and "
                         f"no squeeze follows; a finger is judged stopped when the target lies inside the surface it meets")
        try:
            facts = self._finger_facts(side, posture, snap, offs)
        except Exception as e:  # noqa: BLE001 - facts are information; the close itself stands
            facts = {"fingers_note": f"the per-finger facts could not be computed ({type(e).__name__})"}
        # Words: "contact" is a single finger's; the hand-level verdict is that all its closing
        # fingers stopped -- not "held", not "gripped", which the harness cannot tell.
        return {"ok": True, "hand": side, "posture": posture,
                **extra_top,
                "before_closing": before,
                "all_closing_fingers_stopped": contact is not None,
                **({"thumb_stage": thumb_stage_rep} if thumb_stage_rep is not None else {}),
                "summary": summary,
                **({"finger_stops": finger_stops} if finger_stops else {}),
                **({"stop_note": how} if how else {}),
                "stopped_at": None if contact is None else round(contact, 2 if p.param == "closure" else 1),
                "hold_command": None if hold is None else round(float(hold), 2 if p.param == "closure" else 1),
                **({"hold_eased": hold_eased} if hold_eased else {}),
                **({"hold_inside_mm": round(final - float(hold), 1)} if p.param == "aperture_mm" else {}),
                **({"backed_off": backed_off} if backed_off else {}),
                **({"squeezed": squeezed} if squeezed else {}),
                **({"final_opening_mm": round(final, 1)} if p.param == "aperture_mm" else {}),
                "thumb_index_tip_mm": round(tip_final, 1),
                **({"light_contact": light} if light else {}),
                **({"wrap_note": wrap_note} if wrap_note else {}),
                **({k: v for k, v in _aperture_vs_command(p, hold, final, q_cmd=Q(hold),
                                                           q_meas=snap.hand_deg[side], names=_joint_names(side)).items()
                    if k == "opening_note"} if p.param == "aperture_mm" and hold is not None else {}),
                **({"warning": hint} if hint else {}),
                "steps": steps, **facts,
                "note": ((f"all_closing_fingers_stopped = its contact fingers ({', '.join(cf_words)}) all stopped against "
                          f"something and the hand holds the command of that step (with only some of them stopped, the "
                          f"others close on); openings are between the contact surfaces on the hand model, from the joints"
                          if contact_post else
                          "all_closing_fingers_stopped = the closing fingers all stopped following and the hand holds the "
                          "command of that step")
                         + f"; finger_stops gives each finger and the rule that stopped it, over {self.cfg.contact_window} (lag "
                           f"rule: its flexion joints at least {self.cfg.contact_lag_deg:g} deg behind the command, the lag "
                           f"growing while the finger follows less than {100 * self.cfg.contact_follow_share:g}% of the "
                           f"commanded motion; travel rule: it moved less than {100 * self.cfg.stall_ratio:g}% of its "
                           f"commanded travel); with more than two closing fingers, a finger that did not move in the "
                           f"last two steps counts with the stopped ones. Once all count as stopped the command stops "
                           f"advancing (it never runs on to the target) and squeeze_mm, if given, closes it that much "
                           f"further; steps[].fingertips_mm = each closing fingertip's [commanded, measured] travel in "
                           "that step; fingers gives commanded and measured joint angles; before_closing = the command the hand held in this "
                           "posture (null: none), the measured opening, and the command the closing steps start from. A finger stops against "
                           "whatever it meets (the object, the "
                           "table, another finger); this does not show that the object is between the fingers or held"),
                **({"_per_finger_stall": per_finger} if per_finger else {}),
                **({"_finger_check": finger_check} if finger_check else {})}

    def _closing_floor(self, side, snap, posture, start, target, Q, samples: int = 24) -> dict[str, Any]:
        """Where the closing path (start -> target, the commands Q(v)) takes the hand's lowest finger point relative to
        the table, with the hand where it is now. Facts for before_closing; a refusal when the
        closing would start below the floor; the target limited to just before the floor is reached."""
        from we_robot.kinematics import Pose

        floor = float(self.cfg.shape_tip_floor_m)
        pose = Pose(tuple(snap.tcp_p[side]), tuple(snap.tcp_q[side]))
        vals = np.linspace(start, target, samples + 1)
        # Match the step check's CAD meshes where available. Sampled points can miss the lowest part of a finger.
        mesh = self.backend.finger_over_table(side, [Q(v) for v in vals])
        if mesh is not None:
            lows = [(z, part) for part, z in mesh]
        else:
            lows = []
            for v in vals:
                pts = g._points().points(side, pose, np.radians(Q(v)))
                lows.append(min((g.over_table(snap, x), k) for k, x in pts.items() if k != "tcp"))
        z = [lo[0] for lo in lows]
        i_min = int(np.argmin(z))
        facts = {"lowest_finger_part_over_table_cm": {"now": round(z[0] * 100, 1), "by_the_target": round(z[-1] * 100, 1),
                                                      "lowest_on_the_way": round(z[i_min] * 100, 1),
                                                      "at_command": round(float(vals[i_min]), 2),
                                                      "part": str(lows[i_min][1]).replace("_", " ")}}
        out: dict[str, Any] = {"facts": facts}
        below = [i for i, x in enumerate(z) if x < floor]
        if below:
            i = below[0]
            if i == 0:
                out["refuse"] = (f"the {facts['lowest_finger_part_over_table_cm']['part']} is already "
                                 f"{z[0] * 100:.1f} cm over the table, below the floor ({floor * 100:.1f} cm): raise the "
                                 f"hand before closing")
                return out
            out["target"] = float(vals[i - 1])
            facts["target_limited"] = (f"closing on past {vals[i - 1]:.1f} would take the {str(lows[i][1]).replace('_', ' ')} "
                                       f"below the floor ({floor * 100:.1f} cm under the table surface); the closing goes "
                                       f"at most to {vals[i - 1]:.1f}")
        under = [i for i, x in enumerate(z) if x < 0.0]
        if under:
            i = under[0]
            facts["table_warning"] = (f"with the hand where it is, the closing takes the {str(lows[i][1]).replace('_', ' ')} "
                                      f"below the table surface from command {vals[i]:.1f} on (lowest "
                                      f"{z[i_min] * 100:.1f} cm): the fingers meet the table there and stop on it, which "
                                      f"reads as stopping against something; raising the hand by "
                                      f"{-z[i_min] * 100 + 0.3:.1f} cm keeps every finger part above it")
        return out

    def _tip_travel(self, hist, posture) -> dict[str, list[float]]:
        """Each closing fingertip's [commanded, measured] travel (mm) in the last step (facts)."""
        (c0, m0), (c1, m1) = hist[-2], hist[-1]
        return {f.replace("_finger", ""): [round(float(np.linalg.norm(c1[f] - c0[f])) * 1000, 1),
                                           round(float(np.linalg.norm(m1[f] - m0[f])) * 1000, 1)]
                for f in self._closing_fingers(posture)}

    def _closing_fingers(self, posture: str) -> tuple[str, ...]:
        """The fingers that close in a posture (library `fingers`; the others are tucked or still)."""
        try:
            return tuple(self.library.get(posture).fingers) or FINGERS
        except Exception:  # noqa: BLE001
            return FINGERS

    def _finger_facts(self, side, posture, snap, offs=None) -> dict[str, Any]:
        """Report each finger's joint lag, its contact point or fingertip position, and the distance to the
        nearest measured surface."""
        from scipy.spatial import cKDTree

        hand = g._hand(side)
        cmd_post = self.state.posture.get(side)
        if not cmd_post or cmd_post[1] is None:
            return {}
        q_cmd = self.posture_joints(side, cmd_post[0], cmd_post[1])     # (a hook's thumb where its stage left it)
        if offs is not None:
            q_cmd = q_cmd + np.asarray(offs, float)     # the changes the closing kept (fingers set directly)
        q_now = np.asarray(snap.hand_deg[side], float)
        active = self._closing_fingers(posture)
        pts_h = {f: np.asarray(v, float) for f, v in hand.tips(np.radians(q_now)).items()}
        kind = {f: "tip" for f in active}
        contact_post = self.is_contact_posture(posture)
        if contact_post:     # every contact posture, its contact points at the MEASURED joints
            c = self.contacts_on(side, posture, q_now)
            for f, pt in c["points"].items():
                pts_h[f] = np.asarray(pt, float)
                kind[f] = "contact point"
        pts = {f: g.to_base(snap, side, pts_h[f]) for f in active}
        ref = g.to_base(snap, side, self.reference_hand(side, "posture", snap)[0])
        near_objs = []
        for oid, o in self.state.objects.items():
            P = np.asarray(o.get("points", []), float)
            if len(P) and float(np.min(np.linalg.norm(P - ref, axis=1))) < 0.08:
                near_objs.append((float(np.min(np.linalg.norm(P - ref, axis=1))), oid, P))
        near_objs.sort(key=lambda x: x[0])
        fingers = {}
        for f in active:
            lag = float(np.abs(q_now[FINGERS.index(f) * 4:FINGERS.index(f) * 4 + 4]
                               - q_cmd[FINGERS.index(f) * 4:FINGERS.index(f) * 4 + 4]).max())
            i = FINGERS.index(f) * 4
            row = {"short_of_command_deg": round(lag, 1), "command_deg": _r(q_cmd[i:i + 4], 1),
                   "measured_deg": _r(q_now[i:i + 4], 1), f"{kind[f]}_at": _r(pts[f])}
            if near_objs:
                d, _ = cKDTree(near_objs[0][2]).query(pts[f])
                row[f"from_{self.object_words(near_objs[0][1])}_cm"] = round(float(d) * 100, 1)
            fingers[f.replace("_finger", "")] = row
        out: dict[str, Any] = {"fingers": fingers}
        if near_objs:
            _, oid, P = near_objs[0]
            o = self.state.objects[oid]
            since = self.state.motions - int(o.get("motions_at", self.state.motions))
            about = (f"distances to the surface of `{self.object_words(oid)}` the camera measured at decision "
                     f"{o.get('measured_at')} ({since} motion{'s' if since != 1 else ''} ago; only the side it saw; "
                     f"about 5 mm)")
            if contact_post:
                opp = [f for f in self.contact_fingers(posture) if f != "thumb"]
                a = g.to_base(snap, side, np.asarray(c["points"]["thumb"], float))
                b = g.to_base(snap, side, np.mean([np.asarray(c["points"][f], float) for f in opp], axis=0))
                axis = (b - a) / max(float(np.linalg.norm(b - a)), 1e-6)
                mid = (a + b) / 2
                close = P[np.linalg.norm(np.cross(P - mid, axis), axis=1) < 0.015]
                if len(close) >= 5:
                    proj = (close - mid) @ axis
                    about += (f"; the measured surface spans {float(proj.max() - proj.min()) * 1000:.0f} mm along the "
                              f"line from the thumb's contact point to the opposing ones'"
                              f"{'' if len(opp) == 1 else ' centre'}, which are "
                              f"{float(np.linalg.norm(b - a)) * 1000:.0f} mm apart (on the fingers' axes)")
            out["near_object"] = about
        return out


def _overlay(jpeg: bytes, masks, k: int, pixels, cam, geo) -> bytes | None:
    """The ego image with the candidate masks (the chosen one filled, the others outlined and numbered), the given
    pixels, and the measured axes drawn from the centre (red longest, green middle, blue thinnest)."""
    try:
        import cv2

        im = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        cols = [(60, 200, 60), (40, 160, 255), (255, 120, 40)]
        for i, m in enumerate(masks):
            mm = m.astype(np.uint8)
            if mm.shape[:2] != im.shape[:2]:
                mm = cv2.resize(mm, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
            cs, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if i == k:
                tint = im.copy()
                tint[mm > 0] = (0.5 * im[mm > 0] + 0.5 * np.array(cols[i % 3])).astype(np.uint8)
                im = tint
            cv2.drawContours(im, cs, -1, cols[i % 3], 2 if i == k else 1)
            if cs:
                x, y, w, h = cv2.boundingRect(max(cs, key=cv2.contourArea))
                cv2.putText(im, str(i + 1), (x + 2, max(12, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cols[i % 3], 2)
        for u, v in pixels:
            cv2.drawMarker(im, (int(u), int(v)), (255, 255, 255), cv2.MARKER_CROSS, 10, 2)
        if geo is not None:
            T = np.linalg.inv(np.asarray(cam.T_world_optical, float))
            c = np.asarray(geo["_centre"], float)
            pts = [c] + [c + np.asarray(a) * max(0.03, e / 2) for a, e in zip(geo["_axes"], geo["_extents"])]
            pc = np.array([T[:3, :3] @ p + T[:3, 3] for p in pts])
            uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(cam.K, float),
                                      np.asarray(cam.distortion, float))
            uv = uv.reshape(-1, 2).astype(int)
            for j, col in zip((1, 2, 3), ((0, 0, 255), (0, 200, 0), (255, 0, 0))):
                cv2.arrowedLine(im, tuple(uv[0]), tuple(uv[j]), col, 2, tipLength=0.2)
        ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return enc.tobytes() if ok else None
    except Exception:  # noqa: BLE001 - an overlay is a convenience
        return None


def _refusal_hint(rep: dict[str, Any], ablation: str | None = None) -> str | None:
    """Explain a finger floor refusal using the point moved by move_palm. The no_postures variant has no
    library reference point."""
    texts = " ".join(str(v) for k in ("detail", "refused", "error") if isinstance((v := rep.get(k)), str))
    plan = rep.get("plan") or {}
    texts += " " + " ".join(str(x) for x in plan.get("problems", []) if isinstance(x, str))
    if "fingers may press to" in texts and any(f in texts for f in ("thumb", "index finger")):
        if ablation == "no_postures":
            return "curled grasping fingers reach below the hand's reference point (the point move_palm moves)"
        return "curled grasping fingers reach below the posture's reference point"
    return None


def _aperture_vs_command(p, value, measured_mm: float, note_mm: float = 5.0, q_cmd=None, q_meas=None,
                         names=None) -> dict[str, Any]:
    """Compare measured and commanded openings and list joints more than 5 degrees off target."""
    if p.param != "aperture_mm" or value is None:
        return {}
    d = float(measured_mm) - float(value)
    out: dict[str, Any] = {"opening_mm": round(float(measured_mm), 1), "opening_commanded_mm": round(float(value), 1)}
    if abs(d) > note_mm:
        txt = f"the contact surfaces stand {abs(d):.0f} mm {'wider' if d > 0 else 'narrower'} apart than commanded"
        if q_cmd is not None and q_meas is not None:
            diff = np.asarray(q_meas, float) - np.asarray(q_cmd, float)
            big = sorted(((abs(float(x)), i) for i, x in enumerate(diff) if abs(float(x)) > 5.0), reverse=True)[:4]
            if big:
                nm = names or [str(i) for i in range(len(diff))]
                txt += "; joints more than 5 deg off their command: " + ", ".join(
                    f"{nm[i]} {float(q_meas[i]):.0f} (command {float(q_cmd[i]):.0f})" for _, i in big)
            else:
                txt += "; every joint within 5 deg of its command"
        out["opening_note"] = txt
    return out


def _joint_names(side: str) -> list[str]:
    """The 20 hand joints as short words (thumb cmc_flex, ..., index mcp_abd, ...)."""
    from we_robot.kinematics import Hand

    pre = "r_" if side == "right" else "l_"
    return [n[len(pre):].replace("_finger", "") if n.startswith(pre) else n for n in Hand(side).names]


def _plain(o):
    """Convert NumPy values to JSON-compatible numbers and lists."""
    if isinstance(o, np.ndarray):
        return np.round(o.astype(float), 4).tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def render(name: str, rep: dict[str, Any]) -> str:
    """The model-facing text of a report: compact JSON (field names say what they are). Keys starting
    with "_" are evidence only (record-only checks under evaluation) and are not shown to the model."""
    return f"{name}: " + json.dumps({k: v for k, v in rep.items() if not k.startswith("_")}, default=_plain,
                                    ensure_ascii=False, separators=(", ", ": "))
