"""System prompt and per-decision state text (fixed per run, same for every model)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from we_harness import HARNESS_ROOT
from we_harness import geometry as g
from we_harness.backends.base import Snapshot
from we_harness.context import MEMO_MAX_CHARS


def load_embodiment(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def model_facts(*, cartesian=False) -> list[str]:
    """Read joint ranges and hand dimensions from the same URDF used for motion checks and clipping."""
    try:
        from we_robot.kinematics import FINGERS, Hand
        from we_robot.kinematics import FLANGE_TO_TCP, ArmFK
    except Exception:  # noqa: BLE001 - no robot model on this host
        return []
    out = []
    from we_robot.kinematics import REFERENCE
    if not REFERENCE:
        return ["- Schematic hands for offline testing. No arm dynamics or contact physics."]
    lo, hi = ArmFK().limits()
    arm = ", ".join(f"J{i + 1} {np.degrees(lo[7 + i]):.0f}..{np.degrees(hi[7 + i]):.0f}" for i in range(7))
    out.append(f"- Arm joint ranges in the robot model (deg, both arms): {arm}. The controller's limits (under Arms above) are "
               "tighter, and J7's range shrinks as J6 bends"
               + ("." if cartesian else "; `set_arm_joints` clips a target to them (and reports it)"))
    h = Hand("right")
    lo_h, hi_h = np.degrees(h.lower), np.degrees(h.upper)
    word = {"thumb": "thumb", "index_finger": "index", "middle_finger": "middle", "ring_finger": "ring", "pinky": "little"}
    per = {}
    for fi, f in enumerate(FINGERS):
        per[f] = ", ".join(f"{h.names[4 * fi + j].split(f + '_')[-1]} {lo_h[4 * fi + j]:.0f}..{hi_h[4 * fi + j]:.0f}"
                           for j in range(4))
    fingers = [f for f in FINGERS if f != "thumb"]
    same = len({per[f] for f in fingers}) == 1
    txt = f"thumb {per['thumb']}; " + (f"index, middle, ring and little each {per[fingers[0]]}" if same else
                                         "; ".join(f"{word[f]} {per[f]}" for f in fingers))
    out.append(f"- Hand joint ranges (deg, the robot model, the same for both hands): {txt}. Commands outside them are "
               f"clipped to them (and reported)")
    # Describe which way each joint turns using the hand model.
    out.append("- What each hand joint does (the robot model, both hands alike; tip travel for +10 deg from an open hand): "
               "index, middle, ring, little: mcp_flex, pip and dip bend the finger toward the palm (+ curls; about 18, "
               "9 and 4 mm), mcp_abd moves it sideways (+ toward the little-finger side, - toward the thumb side; about "
               "15 mm). Thumb: cmc_abd swings it out in front of the palm, facing the fingers, when negative (+ back "
               "toward the back of the hand; about 16 mm); cmc_flex + swings it across the palm toward the little finger "
               "(about 13 mm); mcp and ip + bend it toward the little-finger side (about 11 and 5 mm)")
    tips = h.tips(np.zeros(20))

    def first_joint(f):
        child = next(c for c, j in h._by_child.items() if j.name == h.names[4 * FINGERS.index(f)])
        chain, t = h._chain(child), np.eye(4)
        for c in chain[chain.index(h._base) + 1:]:
            t = t @ h._by_child[c].origin
        return t[:3, 3], t

    lengths = ", ".join(f"{word[f]} {np.linalg.norm(tips[f] - first_joint(f)[0]) * 100:.1f}" for f in FINGERS)
    palm = np.linalg.norm(first_joint("index_finger")[0] - first_joint("pinky")[0]) * 100
    from we_harness import geometry as g

    m = g._points().mounts["right"]
    reach = {f: np.linalg.norm(m[:3, 3] - FLANGE_TO_TCP + m[:3, :3] @ tips[f]) * 100 for f in ("middle_finger", "thumb")}
    out.append(f"- Hand size (the robot model): finger length from its first joint to the fingertip (cm): {lengths}; "
               f"palm width across the index and little finger knuckles {palm:.1f} cm; with all joints at 0 the middle "
               f"fingertip is {reach['middle_finger']:.1f} cm from the TCP and the thumb tip {reach['thumb']:.1f} cm")
    return out


#: the budget line of every system prompt template, and what replaces it in a run without a decision limit
BUDGET_LINE = ("- You have a budget of {max_decisions} decisions and {max_minutes} minutes. Refused and invalid calls "
               "count as decisions.")
BUDGET_LINE_TIME_ONLY = ("- You have {max_minutes} minutes and no limit on the number of decisions. The time limit is "
                         "hard: when it passes, a reply still on its way is dropped and no further call starts.")


def _fingertip_rule(rules: dict[str, Any]) -> str:
    floor = rules.get("fingertip_min_height_over_table_m", 0)
    if floor > 0:
        return f"- Each fingertip stays at least {floor * 100:.12g} cm above the table surface."
    if floor < 0 and not rules.get("fingertips_may_not_go_below_table"):
        return (f"- A fingertip may go at most {-floor * 100:.12g} cm below the table surface "
                "as computed from the joints (pressing on the table); deeper is refused.")
    return "- No fingertip may go below the table surface."


def system_prompt(template: Path, embodiment: dict[str, Any], library, condition: str,
                  max_decisions: int | None, max_minutes: float, max_output_tokens: int | None = None,
                  ablation: str | None = None, *, cartesian=False, actions=None,
                  memo_max_chars: int = MEMO_MAX_CHARS) -> str:
    from we_harness.ablation import embodiment_for
    from we_harness.actions import ActionConfig

    embodiment = embodiment_for(embodiment, ablation)     # no_calibration: the camera facts without calibration
    emb_lines = [f"- Arms: {embodiment['arms']['model']}. {embodiment['arms']['tcp']}. {embodiment['arms']['known_limits']}.",
                 f"- Hands: {embodiment['hands']['model']}. Joint order: {embodiment['hands']['joint_order']}. {embodiment['hands']['gloves']}."]
    emb_lines += model_facts(cartesian=cartesian)
    emb_lines += [f"- Measured: {m}." for m in embodiment["hands"]["measured"]]
    emb_lines += [f"- Camera {k}: {v}." for k, v in embodiment["cameras"].items()]
    box = embodiment["arms"]["workspace_box_m"]
    r = embodiment["rules"]
    rules = [f"- Each hand's TCP stays inside x {box['min'][0]}..{box['max'][0]}, y {box['min'][1]}..{box['max'][1]}, z {box['min'][2]}..{box['max'][2]} m.",
             _fingertip_rule(r),
             f"- Each wrist camera's optical centre stays at least {r['wrist_camera_min_height_over_table_m'] * 100:.12g} cm above the table.",
             *([("- Arms, wrist cameras (mount and housing) and palms may touch the table but go no lower"
                 if r["body_min_height_over_table_m"] == 0 else
                 f"- No part of an arm, wrist camera (mount and housing) or palm may go below "
                 f"{r['body_min_height_over_table_m'] * 100:.12g} cm over the table")
                + " (fingers excepted, see above); the state "
                "reports each side's lowest such part. With the palm facing down the wrist camera mount is often lower "
                "than the fingertips."] if "body_min_height_over_table_m" in r else []),
             f"- The two hands' fingertip and wrist points stay at least {r['hands_min_gap_m'] * 100:.12g} cm apart. On the "
             "parts' shapes, checked before each step: "
             + (f"a hand (palm or finger) keeps at least {r['hand_cross_gap_m'] * 1000:.12g} mm from anything of the other side, "
                f"and the arms, adapters and wrist cameras of the two sides keep at least {r['arm_cross_gap_m'] * 1000:.12g} mm "
                if "hand_cross_gap_m" in r else "no part of one side may touch any part of the other ")
             + "(the state reports how close the two sides' closest parts are).",
             f"- The arm moves at most {r['max_tcp_speed_m_s'] * 100:.12g} cm/s; a long move takes time but counts as one decision.",
             "- " + r["note"] + "."]
    if condition == "gripper":
        from we_robot.hands.gripper import Gripper

        lo, hi = Gripper(library).width_range("right")   # gripper.v1: the thumb-index fingertip distance (pinch_pad)
        postures = (f"Each hand is used as a parallel gripper through the `gripper` tool: an opening width between "
                    f"the thumb tip and the index fingertip, {lo:.0f} to {hi:.0f} mm.")
    else:
        lines = ["Postures available to `set_hand_shape` and `close_hand` (each checked offline for finger collisions along "
                 "its whole range; whether it has been run on the robot is said for each). Each has a reference point "
                 "(used by `move_palm` reference \"posture\"). Contact points, reference points and openings are "
                 "computed from the joint angles on the hand model (its CAD shape, without the gloves): where a real "
                 "object touches depends on its shape, the gloves and how closely the fingers follow their command, so "
                 "they can differ from the real contact by several millimetres. Openings (`aperture_mm`) are the free "
                 "space between a posture's contact surfaces along its grasp axis: 0 = the surfaces meet on the model, "
                 "below 0 they press into each other. Diameters (`diameter_mm`) are the object's. The numbers below "
                 "(axis angles, contact-axis angles, finger parts past the contact centre, fingers that stay still) are "
                 "computed for the right hand; the left hand is its mirror image, so in terms of its own thumb side, palm "
                 "normal and finger direction they are the same. Words used below for the contact postures (the pinches, "
                 f"tripods, quadpods, palmar): their reference is the contact midpoint: {CONTACT_NOTE}; "
                 f"`contact_finger_direction` is {AXIS_MEANING['contact_finger_direction']}; `contact_face_normal` is "
                 f"{AXIS_MEANING['contact_face_normal']}; \"below N the closing fingers touch in the collision model\": "
                 "that model is a few mm larger than the hand's surface, and below that opening the closing presses the "
                 "fingers together."]
        for d in library.describe():
            use = POSTURE_USE.get(d["name"], "")
            if d["range"] is not None:   # the range BOTH hands accept (the left pinch_pad ends at 49.5, the right at 49.9)
                rs = [library.get(d["name"]).range(s) for s in ("right", "left")]
                d = {**d, "range": (max(r[0] for r in rs), min(r[1] for r in rs))}
            rng = "" if d["range"] is None else f"; {d['param']} {d['range'][0]:g}..{d['range'][1]:g}"
            if d.get("press_from") is not None:
                rng += {"aperture_mm": f" (below {d['press_from']:g} the closing fingers touch in the collision model)",
                        "diameter_mm": f" (below {d['press_from']:g} the fingers close further in than an object of that size)"
                        }.get(d["param"], f" (below {d['press_from']:g} the fingers press on each other)")
            p = library.get(d["name"])
            rng += (_thumb_stage_words(p, d["range"], library) + _hook_bar_words(p, d["range"], library)
                    + _wide_preshape_words(p, library))
            if d.get("preshape_mm"):
                rng += f"; set_hand_shape with a diameter opens the fingers {d['preshape_mm']:g} mm wider"
            contact = p.param == "aperture_mm" and bool(p.contacts)
            note = "the contact midpoint, at the current opening" if contact else d.get("reference_note")
            ref = f"; reference: {note}" if note else ""
            if p.contacts:
                ref += "; contact points: " + ", ".join(_contact_words(f, e) for f, e in p.contacts.items())
            ref += _reference_drift_words(p, library)
            ref += "".join(f"; also `{k}`: {v}" for k, v in (d.get("extra_references") or {}).items())
            ax = _axis_words(p, library)
            status = _robot_status(p)
            lines.append(f"- {d['name']} ({status}): {POSTURE_SHAPE.get(d['name'], d['description'])}{rng}{ref}"
                         + (f". Axes: {ax}" if ax else ". No axis of its own")
                         + (f". Geometry: {use}" if use else ""))
        postures = "\n".join(lines)
    from we_harness.ablation import omit_inline_shape_prompt, prompt_template

    actions = actions or ActionConfig()
    text = prompt_template(Path(template).read_text(), ablation)
    if cartesian:
        from .cartesian import adapt_prompt
        text = adapt_prompt(text)
    if cartesian or not actions.shape_on_the_way:
        text = omit_inline_shape_prompt(text)
    if max_decisions is None:      # no decision limit: the budget line states the time only
        if BUDGET_LINE not in text:
            raise ValueError(f"{template}: no budget line to rewrite for a run without a decision limit")
        text = text.replace(BUDGET_LINE, BUDGET_LINE_TIME_ONLY)
    return text.format(
        **actions.prompt_fields(), memo_max_chars=memo_max_chars,
        max_decisions=max_decisions, max_minutes=f"{max_minutes:g}", frame=embodiment["frame"],
        # Include reasoning in the per-reply output budget.
        output_limit=(f" Each reply has at most {max_output_tokens} output tokens, your thinking included; a reply cut "
                      f"off at that limit before its tool calls executes nothing." if max_output_tokens else ""),
        table_z_m=embodiment["table_z_m"], embodiment="\n".join(emb_lines), postures_text=postures,
        rules="\n".join(x for x in rules if x))


# Describe the contact geometry of each optional posture. The model decides when to use it.
POSTURE_SHAPE = {
    "open": "all fingers open, slightly curled",
    "point": "index straight, thumb 0.2 curled, middle, ring and little fingers tucked toward the palm",
    "pinch_pad": "the thumb and index fingertips pad to pad, at the centres of their first segments (distal "
                 "phalanges); middle, ring and little fingers tucked",
    "hook": "all four fingers curl together into a hook that closes like a shrinking circle: first mostly the knuckles "
            "(MCP) flex with the fingers nearly straight, then all three joints bend together so each finger stays a "
            "round arc around a bar at the finger roots, and only in the last part do the middle and fingertip joints "
            "(PIP, DIP) close the ring, the fingertips last; the four fingertips flush; the thumb waits opened out to "
            "the side (away from the ring's entry) while the fingers close; on the robot an object entering the ring "
            "after closure ~0.5 stays at the finger roots; one already against the straight fingers at closure 0 is "
            "swept 16-25 mm toward the palm by the closing knuckles",
    "hook_index": "the index finger alone curls into a hook that closes like a shrinking circle (first mostly the "
                  "knuckle, then all three joints together as a round arc, the PIP and DIP closing the ring last), turned "
                  "a little toward the thumb side; middle, ring and little fingers tucked; the thumb waits opened out to "
                  "the side while the finger closes; at closure 0.5 the hooked finger is bent about 90 deg in all, the "
                  "fingertip at right angles to the finger root (the knuckle, middle and end joints share the bend), so "
                  "the hook can be slid sideways through a handle; held by one hooked finger only, an object can swing "
                  "about that finger",
    "hook_index_middle": "the index and middle fingers curl together into a hook that closes like a shrinking circle "
                         "(first mostly the knuckles, then all three joints together as a round arc, the PIP and DIP "
                         "closing the ring last), side by side, their fingertips flush; ring and little fingers tucked; "
                         "the two fingers held close together while the hook is open (up to closure 0.4, spreading to "
                         "their closed abduction by 0.7); the thumb waits opened out to the side while the fingers close; "
                         "at closure 0.5 the hooked fingers are bent about 90 deg in all, the fingertips at right angles "
                         "to the finger roots (the knuckle, middle and end joints share the bend), so the hook can be slid "
                         "sideways through a handle; held by one hooked finger only, an object can swing about that finger",
    # The flat posture slightly spreads the fingers within the little finger's joint limits.
    "flat": "all four fingers straight and side by side along the palm, fanned out slightly (about 30 mm between "
            "neighbouring fingertips); the thumb straight in the palm's "
            "plane, a gap from the index finger; the palm cannot lie flat on a surface below it: with the palm normal "
            "straight down the wrist camera housing hangs about 7 cm below the palm centre",
    "lateral": "index finger curled; the thumb pad presses on the side of its middle phalanx; middle, ring and little "
               "fingers tucked",
    "tripod": "thumb pad against the index and middle fingertip pads, both fingers curled at their middle joints; ring and little fingers tucked",
    "quadpod": "thumb pad against the index, middle and ring fingertip pads, those fingers curled at their middle joints; little finger tucked",
    # contact further toward the fingertips, the fingers curled more
    "tripod_tip": "thumb, index and middle pads 6 mm back from the fingertips, the thumb against the other two, the fingers curled so that part of the pad faces the other side; ring and little fingers tucked",
    "quadpod_tip": "thumb, index, middle and ring pads 6 mm back from the fingertips, the thumb against the other three, the fingers curled so that part of the pad faces the other side; little finger tucked",
    "sphere": "all five fingers spread and curled around a ball held in the hand, the palm on the ball for large "
              "balls; the parameter is the ball's diameter",
}

def _thumb_stage_words(p, rng, library) -> str:
    """A hook's closure, its thumb stage and how far the hook opens at each closure, from the
    library: `thumb_stage` (from, per-closure thumb facts) and the keyframes' `mouth_mm` / `crook_free_diameter_mm`."""
    ts = p.thumb_stage_from()
    if p.param != "closure" or ts is None or rng is None:
        return ""
    lo, hi = rng
    under = [FINGER_WORD.get(b, b) for a, b in p.press_pairs if a == "thumb"] or ["index"]
    whose = (f"{under[0]} finger's middle phalanx" if len(under) == 1
             else f"{', '.join(under[:-1])} and {under[-1]} fingers' middle phalanges")
    # from its wait opened out to the side the thumb first comes over the outside of the hooked
    # fingers (design `thumb_via_mm` out from them at `thumb_via_at`), then straight down
    stage_info = p.thumb_stage or {}
    via = (f"over the outside of the hooked fingers ({stage_info['thumb_via_mm']:g} mm out from them at "
           f"{stage_info['thumb_via_at']:g}) and then straight down" if stage_info.get("thumb_via_mm") is not None
           and stage_info.get("thumb_via_at") is not None else "straight down")
    out = (f" ({lo:g} = nearly straight, {ts:g} = closed; from {ts:g} to {hi:g} the hooked fingers hold their closed "
           f"joints and only the thumb moves, coming {via} onto the outside of the {whose}")
    stage = [r for r in (p.thumb_stage or {}).get("right") or [] if r.get("closure") is not None]
    touch = next((r for r in stage if r.get("press")), None)
    if touch is not None:
        them = "it" if len(under) == 1 else "them"
        out += f": on the hand model it touches {them} at {touch['closure']:g}"
        last = stage[-1]
        # Prefer the mesh gap. Older descriptions specify pad stand-off.
        depth = last.get("mesh_gap_mm", last.get("pad_off_mm"))
        if depth is not None and depth < 0:
            out += f" and presses {-depth:g} mm into {them} at {last['closure']:g}"
    out += ")"
    keys = {round(float(k["param"]), 2): k for k in _keyframes(library, p.name, "right")}
    mouth = [(v, keys[v]["mouth_mm"]) for v in sorted(keys) if v <= ts + 1e-9 and keys[v].get("mouth_mm") is not None
             and abs(v * 5 - round(v * 5)) < 1e-6]   # every 0.2
    if mouth:
        out += ("; between the fingertips and the palm (hand model) the hook's mouth is "
                + ", ".join(f"{m:.0f} mm at {v:g}" for v, m in mouth))
    crook = [(v, keys[v]["crook_free_diameter_mm"]) for v in sorted(keys) if v <= ts + 1e-9
             and keys[v].get("crook_free_diameter_mm") is not None and abs(v * 10 - round(v * 10)) < 1e-6]
    if crook:
        out += ("; once the fingers and the palm enclose a bar, the largest bar they enclose is "
                + ", ".join(f"{c:.0f} mm at {v:g}" for v, c in crook))
    return out


def _wide_preshape_words(p, library) -> str:
    """Return the widths of the keyframes marked as wide preshapes."""
    wide = sorted((k for k in _keyframes(library, p.name, "right") if k.get("wide_preshape")), key=lambda k: k["param"])
    if not wide:
        return ""
    if len(wide) == 1:
        k = wide[0]
        size = f", {k['tip_gap_mm']:.0f} mm between the thumb tip and the fingertips" if k.get("tip_gap_mm") else ""
        return f"; {k['param']:g} is no wrap but a wide preshape: the fingers and the thumb opened out of the wrap{size}"
    vals = " and ".join(f"{k['param']:g}" for k in wide)
    gaps = [k["tip_gap_mm"] for k in wide if k.get("tip_gap_mm")]
    size = (f" ({' and '.join(f'{x:.0f}' for x in gaps)} mm between the thumb tip and the index fingertip)"
            if len(gaps) == len(wide) else "")
    return f"; {vals} hold nothing: wide preshapes, the fingers and the thumb opened wider than the grip{size}"


def _doc(library) -> dict:
    return getattr(library, "doc", None) or {}


#: The hook reference fits a 16 mm bar. Compute the outward offset for thicker bars.
HOOK_REF_BAR_MM = 16.0
HOOK_BAR_EXAMPLES_MM = (20, 25, 30, 40)
HOOK_BAR_DIR_AT = (0.6, 0.8, 1.0)


def _hook_bar_words(p, rng, library) -> str:
    """For a hook: how far a bar thicker than the one its reference fits lies from that reference, and in which
    direction (perpendicular to the hooked fingers' proximal phalanges on the palm side, along the hand's axes, at a
    few closures; computed on the hand model from the library's joints, the same on both hands)."""
    if p.param != "closure" or p.thumb_stage_from() is None or rng is None:
        return ""
    from we_harness import geometry as g

    hooked = [FINGER_WORD[f] for f in (p.fingers or ()) if f != "thumb"]
    dirs = []
    try:
        for v in HOOK_BAR_DIR_AT:
            q = np.asarray(library.joints_deg("right", p.name, v), float)
            ds = []
            for f in hooked:
                a, b = g.hand_point_hand("right", f"{f}_mcp_flex", q), g.hand_point_hand("right", f"{f}_pip", q)
                ax = (b - a) / np.linalg.norm(b - a)
                y = np.array([0.0, 1.0, 0.0])                       # out of the palm, hand frame
                d = y - ax * float(y @ ax)
                ds.append(d / np.linalg.norm(d))
            dm = np.mean(ds, axis=0)
            dm = g.hand_axes_matrix("right").T @ (dm / np.linalg.norm(dm))
            dirs.append(f"[{dm[0]:.2f}, {dm[1]:.2f}, {dm[2]:.2f}] at {v:g}")
    except Exception:  # noqa: BLE001 - a fact only
        return ""
    ex = ", ".join(f"{d:g} mm: {(d - HOOK_REF_BAR_MM) / 2:g} mm" for d in HOOK_BAR_EXAMPLES_MM)
    return (f"; its reference point is where the centre of a {HOOK_REF_BAR_MM:g} mm bar lies (about 2 mm off the skin of "
            f"the proximal phalanges); a bar of diameter D has its centre (D - {HOOK_REF_BAR_MM:g})/2 mm farther out "
            f"({ex}), perpendicular to the proximal phalanges on the palm side, which along the hand's axes [thumb "
            f"side, palm normal, finger direction] (as reference_offset takes them) is " + ", ".join(dirs))


def _keyframes(library, name: str, side: str) -> list[dict]:
    """The posture's keyframes as the library stores them (with their per-frame facts)."""
    return list(((_doc(library).get("postures") or {}).get(name) or {}).get(side) or [])


#: the reference of every contact posture
CONTACT_NOTE = ("between the thumb's contact point and the opposing contact points (the midpoint of the thumb's point "
                "and the opposing points' centre), at the current opening")
def _ran_on_robot(p) -> bool:
    return p.verified == "rig"


def _robot_status(p) -> str:
    return "run on the robot" if _ran_on_robot(p) else "checked offline only, not yet run on the robot"


def _contact_words(finger: str, e: dict) -> str:
    w = FINGER_WORD.get(finger, finger)
    if e.get("at", "pad") == "pad":
        back = e.get("from_tip_mm")
        return f"{w} pad" + ("" if back is None else f" {back:g} mm back from the fingertip")
    if e.get("at") == "segment":
        part = e["link"].replace(f"{finger}_", "")
        seg = {"distal": "first segment (distal phalanx)", "middle": "middle phalanx",
               "proximal": "proximal phalanx"}.get(part, part)
        whose = f"{w}{'' if finger == 'thumb' else ' finger'}'s {seg}"
        back = e.get("from_tip_mm")
        at = "" if back is None else f", {back:g} mm back from its tip"
        if e.get("face") == "side":     # the thumb's side faces the fingers (palmar), a finger's the thumb
            return f"the side of the {whose}, facing the {'fingers' if finger == 'thumb' else 'thumb'}{at}"
        side = {"pad": ", pad side"}.get(e.get("face"), "")
        return (f"the {whose}{side}{at}" if back is not None else f"the centre of the {whose}{side}")
    links = " or ".join(x.replace(f"{finger}_", "").replace("distal", "distal phalanx").replace("middle", "middle phalanx")
                        for x in e.get("links", []))
    return f"the {w}{'' if finger == 'thumb' else ' finger'}'s {links} where the {FINGER_WORD.get(e['from'], e['from'])} pad pushes"


AXIS_MEANING = {"pinch_axis": "from the thumb's contact point to the other one",
                "grasp_axis": "from the thumb's contact point to the opposing points' centre",
                "finger_row": "along the row of the opposing contact points, from the index finger's",
                "rim_axis": "the circle's normal",
                "handle_axis": "along the handle, from the heel of the hand toward the index finger",
                "object_axis": "the wrapped cylinder's axis",
                "bar_axis": "the hooked bar's axis: the normal of the plane the hooked fingers curl in",
                "pointing": "along the straight index finger",
                "support_normal": "out of the palm-side surface the flat hand offers (palm heel and finger pads)",
                "contact_finger_direction": "the way the contact fingers point, always perpendicular to "
                                            "contact_face_normal (orient can meet both exactly), as close to 'the "
                                            "contact fingers' lowest parts level' when it points straight down as that "
                                            "allows",
                "contact_face_normal": "the mean normal of the opposed contact faces, from the thumb's face toward the "
                                       "opposing ones"}


def _axis_words(p, library=None) -> str:
    """Each axis of a posture with its angle to the hand's own axes (right hand; the left mirrors it)."""
    _LIB_FOR_RISE[0] = library
    axes = (p.axes or {}).get("right") or {}
    hand = {"thumb side": np.array([1.0, 0, 0]), "palm normal": np.array([0, 1.0, 0]),
            "finger direction": np.array([0, 0, -1.0])}
    out = []
    for i, (k, v) in enumerate(axes.items()):
        v = np.asarray(v, float) / np.linalg.norm(v)
        ang = ", ".join(f"{float(np.degrees(np.arccos(np.clip(v @ h, -1, 1)))):.0f} deg from the {n}" for n, h in hand.items())
        out.append(f"`{k}`{' (the posture axis)' if i == 0 else ''}: {AXIS_MEANING.get(k, k.replace('_', ' '))} ({ang})")
    out += _contact_axis_words(p, hand)
    out += _still_finger_words(p, library) if library is not None else []
    return "; ".join(out)


def _reference_drift_words(p, library) -> str:
    """How far a contact posture's reference (the contact midpoint) and each contact point move while it closes from 60
    to 20 mm or the available range on the right hand. For asymmetric closes, move_palm can use reference_at
    to account for the moving midpoint."""
    if p.param != "aperture_mm" or not p.contacts:
        return ""
    from we_robot.hands.contacts import posture_contacts

    lo, hi = p.range("right")
    a, b = min(hi, 60.0), max(lo, 20.0)
    if a - b < 1.0:
        return ""
    hint = next(iter(((p.axes or {}).get("right") or {}).values()), None)
    c0, c1 = (posture_contacts(g._hand("right"), np.radians(library.joints_deg("right", p.name, v)), p.contacts, hint)
              for v in (a, b))
    d = g.hand_axes_matrix("right") @ (np.asarray(c1["mid"], float) - np.asarray(c0["mid"], float)) * 1000
    moved = {f: float(np.linalg.norm(np.asarray(c1["points"][f], float) - np.asarray(c0["points"][f], float))) * 1000
             for f in p.contacts if f in c0["points"]}
    least = min(moved, key=moved.get)
    pts = ", ".join(f"{FINGER_WORD.get(f, f)} {v:.0f}" for f, v in moved.items())
    c = [int(round(float(x))) for x in d]
    who = FINGER_WORD.get(least, least) + ("" if least == "thumb" else " finger")
    return (f"; closing from {a:g} to {b:g} mm the reference moves {float(np.linalg.norm(d)):.0f} mm (thumb side "
            f"{c[0]:+d}, palm normal {c[1]:+d}, finger direction {c[2]:+d}) and the contact points move {pts} mm "
            f"(least: {who})")


_TIP = {"thumb": "thumb_tip", "index_finger": "index_tip", "middle_finger": "middle_tip", "ring_finger": "ring_tip",
        "pinky": "little_tip"}


def _still_finger_words(p, library) -> list[str]:
    """Identify contact fingers that stop moving near the narrow end of the right hand's aperture range."""
    if p.param != "aperture_mm" or not p.contacts:
        return []
    lo, hi = p.range("right")
    vals = np.arange(lo, hi + 1e-9, 1.0)
    out = []
    for f in p.contacts:
        if f not in _TIP:
            continue
        tips = [g.hand_point_hand("right", _TIP[f], library.joints_deg("right", p.name, v)) for v in vals]
        best = None                                   # the longest stretch over which this fingertip stays within 1.5 mm
        for b in range(len(vals)):
            a = b
            while a > 0 and np.linalg.norm(tips[a - 1] - tips[b]) < 1.5e-3:
                a -= 1
            if best is None or vals[b] - vals[a] > best[1] - best[0]:
                best = (vals[a], vals[b])
        if best and best[1] - best[0] >= 10:
            out.append(f"from {best[1]:.0f} down to {best[0]:.0f} mm the {FINGER_WORD.get(f, f)}"
                       f"{' finger' if f != 'thumb' else ''} stays still (within 1.5 mm): the other contact fingers "
                       "alone close")
    return out


def _contact_axis_words(p, hand) -> list[str]:
    """Library v2.3 contact axes: their angles to the hand's axes over the range (right hand),
    each face's turn from facing the other side, and how far finger parts reach past the contact centre."""
    rows = (getattr(p, "contact_axes_by_param", None) or {}).get("right") or []
    if not rows:
        return []
    lo, hi = rows[0][0], rows[-1][0]
    out = []
    try:
        from we_robot.hands.library import Posture
        names = tuple(getattr(Posture, "CONTACT_VECTORS", ("contact_finger_direction", "contact_face_normal")))
    except Exception:  # noqa: BLE001
        names = ("contact_finger_direction", "contact_face_normal")
    for k in names:
        if k not in rows[0][1]:
            continue
        ends = []
        for v in (lo, hi):
            u = np.asarray(p.contact_axes("right", v)[k], float)
            ends.append(", ".join(f"{float(np.degrees(np.arccos(np.clip(u @ h, -1, 1)))):.0f}" for h in hand.values()))
        meaning = None                                  # defined once at the head of the posture list
        lvl = [e for e in (p.contacts or {}).values() if isinstance(e, dict) and e.get("level_phalanx") and e.get("link")]
        if k == "contact_finger_direction" and lvl:     # pinch_side, lateral
            seg = {"distal": "first segment (distal phalanx)", "middle": "middle segment (middle phalanx)"}.get(
                lvl[0]["link"].rsplit("_", 1)[-1], lvl[0]["link"])
            meaning = (f"the way the contact fingers point, perpendicular to contact_face_normal and to the index "
                       f"finger's {seg}, so with it pointing straight down that segment lies level")
        out.append(f"`{k}`{': ' + meaning if meaning else ''} (deg from the thumb side, palm normal, finger direction: "
                   f"{ends[0]} at {lo:g}, {ends[1]} at {hi:g})")
    # Use the normal closing range. Below zero opening the contact faces can pass each other.
    normal = [(v, r) for v, r in rows if v >= 0] or rows
    fd = [max(r["face_deg"].values()) for _, r in normal if r.get("face_deg")]
    if fd:
        out.append(f"each contact face turns {min(fd):.0f}..{max(fd):.0f} deg from facing the other side over the range "
                   "(0 mm upward; pressing below 0 turns them further)")
    at = []
    for want in (10.0, 30.0, 60.0):
        if normal and normal[0][0] <= want <= normal[-1][0]:
            v, r = min(normal, key=lambda x: abs(x[0] - want))
            if r.get("lowest_above_mm"):
                at.append(f"{max(r['lowest_above_mm'].values()):.0f} mm at {v:.0f}")
    if at:
        out.append("with contact_finger_direction pointing straight down, the contact fingers' lowest parts differ in "
                   "height by " + ", ".join(at))
    out += _closing_rise_words(p, lo, hi)
    bm = [r["beyond_mm"] for _, r in rows if r.get("beyond_mm") is not None]
    if bm:
        out.append(f"with the contact fingers pointing at a surface, the lowest finger part is {min(bm):.0f}..{max(bm):.0f} mm "
                   "past the contact centre")
    tb = [max(r["tips_beyond_plane_mm"].values()) for _, r in rows if r.get("tips_beyond_plane_mm")]
    if tb:
        out.append(f"the fingertips reach {min(tb):.0f}..{max(tb):.0f} mm past the pads' plane, away from the palm")
    return out

def _closing_rise_words(p, lo, hi) -> list[str]:
    """How far the contact fingertips move along the contact finger direction while the posture closes with the hand
    held still (tripod / quadpod D rise 5-10 mm while closing; a fact the model can plan with)."""
    try:
        if p.param != "aperture_mm" or not p.contacts:
            return []
        a, b = min(hi, 60.0), max(lo, 10.0)
        if a - b < 10:
            return []
        d = np.asarray(p.contact_axes("right", a)["contact_finger_direction"], float)
        tips = [_TIP[f] for f in p.contacts if f in _TIP]
        if not tips or _LIB_FOR_RISE[0] is None:
            return []
        lib = _LIB_FOR_RISE[0]

        def h(v):
            q = lib.joints_deg("right", p.name, v)
            return float(np.mean([np.asarray(g.hand_point_hand("right", t, q)) @ d for t in tips]))
        rise = (h(a) - h(b)) * 1000          # + = the tips move against the direction (up when it points down)
        if abs(rise) < 2:
            return []
        return [f"closing with the hand held still from {a:.0f} to {b:.0f} mm, the contact fingertips move "
                f"{abs(rise):.0f} mm {'against' if rise > 0 else 'along'} contact_finger_direction "
                f"({'up' if rise > 0 else 'down'} when it points down)"]
    except Exception:  # noqa: BLE001 - a fact only
        return []


_LIB_FOR_RISE: list = [None]


FINGER_WORD = {"thumb": "thumb", "index_finger": "index", "middle_finger": "middle", "ring_finger": "ring", "pinky": "little"}

POSTURE_USE = {
    "point": "the pointing direction runs along the straight index finger",
    "hook": "the bent fingers close around a bar lying along the bar axis, on the palm side of the hand",
}


def _posture_opening(executor, snap, side) -> str:
    """For a contact posture: its opening between the contact surfaces on the hand model, measured and commanded
    (the same quantity as the posture's parameter)."""
    if executor is None:
        return ""
    try:
        post, _ = executor.posture_now(side, snap)
        if post is None or not executor.is_contact_posture(post[0]):
            return ""
        m = executor.opening_mm(side, post[0], snap.hand_deg[side])
        c = executor.opening_mm(side, post[0], executor._hand_command(side, snap))
        return (f"; {post[0]} opening (between its contact surfaces, hand model) {m:.0f} mm measured / {c:.0f} mm "
                f"commanded")
    except Exception:  # noqa: BLE001 - a fact the state can do without
        return ""


def _v(x, n=3):
    return [round(float(v), n) for v in x]


def _segments(snap, side) -> str:
    """Return each finger's proximal, middle and distal phalanx centres in the base frame."""
    try:
        parts = []
        for fw in g.HAND_POINT_FINGERS:
            pts = [_v(g.to_base(snap, side, g.hand_point_hand(side, f"{fw}_{p}", snap.hand_deg[side])))
                   for p in ("proximal", "middle", "distal")]
            parts.append(f"{fw} {' '.join(pts)}")
        return "; finger phalanx centres (m, proximal middle distal) " + ", ".join(parts)
    except Exception:  # noqa: BLE001 - a fact the state can do without
        return ""


def _pads(snap, side) -> dict:
    try:
        return g.pad_points(snap, side)
    except Exception:  # noqa: BLE001 - a fact the state can do without (the tips are there)
        return {}


def _cmd_opening(executor, snap, side) -> str:
    """The thumb-index opening the command gives."""
    if executor is None or not hasattr(executor, "_hand_command"):
        return ""
    try:
        q = executor._hand_command(side, snap)
        return f" / {float(g._hand(side).gap(np.radians(q)) * 1000):.0f} mm commanded"
    except Exception:  # noqa: BLE001
        return ""


def _off_command(executor, snap, side) -> str:
    """List joints more than 3 degrees from the held command so the model can see tracking lag."""
    if executor is None or not hasattr(executor, "_hand_command"):
        return ""
    try:
        cmd = executor._hand_command(side, snap)
    except Exception:  # noqa: BLE001
        return ""
    from we_harness.actions import _joint_names

    nm = _joint_names(side)
    off = [f"{nm[i]} {cmd[i]:.0f}/{snap.hand_deg[side][i]:.0f}" for i in range(len(cmd))
           if abs(float(cmd[i]) - float(snap.hand_deg[side][i])) > 3.0]
    return f"; hand joints off their command (command/measured deg): {', '.join(off)}" if off else ""


def state_text(snap: Snapshot, decision: int, max_decisions: int | None, elapsed_s: float, max_s: float,
               points: dict[str, Any], posture: dict[str, Any], executor=None) -> str:
    """Per-decision state. Positions in the base frame (m); directions as unit
    vectors plus words (forward/back = +x/-x, left/right = +y/-y, up/down = +z/-z)."""
    s = g.side_summary(snap)
    lines = [f"Decision {decision}{'' if max_decisions is None else f' of {max_decisions}'}; "
             f"{elapsed_s / 60:.1f} of {max_s / 60:.0f} minutes used."]
    for side in ("left", "right"):
        d = s[side]
        cam = d["wrist_camera_over_table_m"]
        head = f"{side} hand:"
        if executor is not None and getattr(executor, "ablation", None) == "no_postures":
            head = f"{side} hand"   # no posture, no posture reference point or axes (the hand points below are posture-free)
        elif executor is not None:
            post, how = executor.posture_now(side, snap)
            ref_h, ref_label = executor.reference_hand(side, "posture", snap)
            ref = g.to_base(snap, side, ref_h)
            head += (f" posture {post[0]}{'' if post[1] is None else f' {post[1]:g}'} ({how})" if post else f" posture: {how}")
            head += f"; reference point [{ref_label}] at {_v(ref)} m"
            if post:
                p = executor.library.get(post[0])
                for name in p.extra_references or {}:
                    head += f"; {name} point at {_v(g.to_base(snap, side, p.extra_reference_m(side, name)))} m"
                _, rot = g.hand_frame(snap.tcp_p[side], snap.tcp_q[side], side)
                for name, a in executor.posture_axes_hand(side, post).items():
                    v = rot @ a
                    head += f"; {name.replace('_', ' ')} {_v(v, 2)} ({g.direction_words(v)})"
        elif posture.get(side):
            head += f" last posture {posture[side][0]} {posture[side][1]}"
        # the order every hand-axis vector input uses: [thumb side, palm normal, finger direction]
        axes = "; ".join(f"{k.replace('_', ' ')} {_v(d['axes'][k], 2)} ({g.direction_words(d['axes'][k])})"
                         for k in ("thumb_side", "palm_normal", "finger_direction"))
        lines.append(
            f"{head}. Orientation: {axes}. "
            f"Palm centre {_v(g.to_base(snap, side, g.named_point_hand(side, 'palm_centre', snap.hand_deg[side])))} m. "
            f"Thumb-index midpoint {_v(d['tip_midpoint'])} m, thumb and index fingertips {d['aperture_mm']:.0f} mm apart measured"
            + _cmd_opening(executor, snap, side)
            + ("" if getattr(executor, "ablation", None) == "no_postures" else _posture_opening(executor, snap, side))
            + "; "
            f"lowest fingertip {d['lowest_tip_over_table_m'] * 100:.1f} cm over the table; "
            f"wrist camera {'?' if cam is None else f'{cam * 100:.1f}'} cm over the table; "
            + (f"lowest part of the arm/camera/palm: {lp['part']} {lp['over_table_m'] * 100:.1f} cm over the table; "
               if (lp := (snap.extra.get("lowest_part") or {}).get(side)) else "") +
            # the wrist against the reference point and the fingers, for the hand's turn now
            (f"{wv}; " if executor is not None and (wv := executor.wrist_vs_reference(snap, side)) else "") +
            f"finger curls {{{', '.join(f'{k}: {v:.2f}' for k, v in d['curls'].items())}}}"
            + (f"; arm joints near a limit: {'; '.join(nl)}" if (nl := (snap.extra.get("near_joint_limits") or {}).get(side)) else "")
            + (f" ({'; '.join(lh)})" if (lh := (snap.extra.get("limit_hints") or {}).get(side)) else "")
            + (f"; arm joints J1..J7 (deg) {aj}" if (aj := (snap.extra.get("arm_joints_deg") or {}).get(side)) else "")
            + f"; hand joints (deg, the hand's joint order) {[round(float(v), 1) for v in snap.hand_deg[side]]}"
            + _off_command(executor, snap, side)
            + "; fingertips (m) " + ", ".join(f"{FINGER_WORD[k]} {_v(v)}" for k, v in g.hand_points(snap, side).items()
                                             if k in FINGER_WORD)
            + "; finger pads (m) " + ", ".join(f"{FINGER_WORD[k]} {_v(v)}" for k, v in _pads(snap, side).items()
                                               if k in FINGER_WORD)
            + _segments(snap, side)
            + ".")
    ag = snap.extra.get("arms_gap")
    lines.append(f"Hands are {g.hand_gap(snap) * 100:.1f} cm apart (closest fingertips/TCPs)"
                 + (f"; the two arms' closest parts (any part, hands included) are {ag['m'] * 100:.1f} cm apart: "
                    f"left {ag['left_part']} and right {ag['right_part']}." if ag else "."))
    # Express wrist image axes in the table frame as the hand rotates.
    cams = []
    no_calibration = executor is not None and getattr(executor, "ablation", None) == "no_calibration"
    for cname in (() if no_calibration else ("wrist_left", "wrist_right")):     # (from the cameras' calibration)
        cam = (snap.cameras or {}).get(cname)
        if cam is None or getattr(cam, "T_world_optical", None) is None:
            continue
        R = np.asarray(cam.T_world_optical, float)[:3, :3]
        right, up, look = R[:, 0], -R[:, 1], R[:, 2]
        cams.append(f"{cname}: image right = {_v(right, 2)} ({g.direction_words(right)}), image up = {_v(up, 2)} "
                    f"({g.direction_words(up)}), looking {_v(look, 2)} ({g.direction_words(look)})")
    if cams:
        lines.append("Wrist camera image directions in the base frame (to turn what an image shows into a move): "
                     + "; ".join(cams) + ".")
    if points and not no_calibration:
        lines.append("Located points: " + "; ".join(f"{k} {_v(x)}" for k, x in points.items()))
    lines += _scene_lines(executor, snap)
    if snap.faults:
        lines.append("Faults: " + "; ".join(snap.faults))
    return "\n".join(lines)


def _scene_lines(executor, snap) -> list[str]:
    """Measured objects, what changed, and what is closest to each hand."""
    out = []
    st = getattr(executor, "state", None)
    hm = getattr(executor, "hm", None)
    if getattr(executor, "scene_note", ""):
        out.append("Scene map: " + executor.scene_note + ".")
    objs = getattr(st, "objects", None) or {}
    if objs:
        parts = []
        for oid, o in sorted(objs.items()):
            up = o.get("upright") or {}
            since = st.motions - int(o.get("motions_at", 0))
            seen = ""
            if hm is not None and hm.decision >= 0:
                v = hm.visible_share(oid)
                seen = "; seen now" if v > 0.6 else ("; partly hidden now" if v > 0.1 else "; not seen now")
            parts.append(f"#{oid}" + (f" `{o['name']}`" if o.get("name") else "") + f": centre {_v(o['centre'])}, "
                         f"footprint {up.get('long_extent_m', 0) * 100:.1f} x {up.get('short_extent_m', 0) * 100:.1f} cm turned "
                         f"{round(up.get('yaw_deg', 0)) + 0:.0f} deg, top {o.get('top_over_table_m', 0) * 100:.1f} cm over the table; measured at "
                         f"decision {o.get('measured_at')}, the robot moved {since} time{'s' if since != 1 else ''} since"
                         + ("" if o.get("reliable", True) else "; that measurement was partial") + seen)
        out.append("Measured objects (each from its latest measurement; any scene change or robot motion since may have "
                   "made it invalid): " + "; ".join(parts))
    if hm is not None and hm.changes:
        names = getattr(executor, "object_words", lambda i: f"#{i}")
        ch = []
        for c in hm.changes:
            who = ", ".join(f"`{names(i)}`" for i in c["ids"]) or "no measured object"
            ch.append(f"around {_v(c['where'], 2)} ({who}): the surface is {abs(c['change_cm']):.1f} cm "
                      f"{'higher' if c['change_cm'] > 0 else 'lower'} over {c['area_cm2']:.0f} cm2 than at decision {c['since_decision']}")
        out.append("The head camera sees changes of more than 1 cm since it last saw these places: " + "; ".join(ch))
    try:
        near = executor.nearest_for_state(snap) if hm is not None else {}
    except Exception:  # noqa: BLE001 - information only
        near = {}
    if any(near.values()):
        out.append("Closest to each hand now (estimated from the head camera): "
                   + "; ".join(f"{s}: " + (", ".join(v) or "nothing within 10 cm") for s, v in near.items()))
    return out


DEFAULT_TEMPLATE = HARNESS_ROOT / "prompts/system.v4.md"
