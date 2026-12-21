"""The v0 tool set, provider-neutral.

Tools are JSON-Schema objects with `additionalProperties: false`; every
argument is listed in `required` and may be null where optional (strict-mode
friendly). Which tools a run exposes is its *hand condition*:

    multifinger   set_hand_shape + close_hand (posture library)
    gripper       gripper only (one width, the common layer's gripper.v1 = pinch_pad)

Arm, perception, memory and ending tools are in every condition. The set is
fixed per run, the same for every model, and recorded in provenance.
"""

from __future__ import annotations

import math
from typing import Any

from we_harness import geometry as _g  # noqa: E402

HANDS = ["left", "right"]
CAMERAS = ["ego_camera", "wrist_left", "wrist_right"]


def _obj(props: dict[str, Any], description: str = "") -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False,
            **({"description": description} if description else {})}


def _vec3(desc: str, nullable: bool = True) -> dict[str, Any]:
    t: Any = ["array", "null"] if nullable else "array"
    return {"type": t, "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": desc}


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    """The same object schema, null also allowed (null = "none", as the move_palm fields say)."""
    return {**schema, "type": [schema["type"], "null"]}


_HAND = {"type": "string", "enum": HANDS, "description": "which hand"}

LOCATE = {
    "name": "locate",
    "description": (
        "Measure a 3D point by marking the SAME physical point in two different camera images. "
        "Give pixel coordinates (x right, y down, origin top-left, in the image as shown) in two cameras, or "
        "in ego_camera alone: the head camera has depth and gives the point directly: the first surface its view ray "
        "meets under that pixel, i.e. a point on the side of the object facing the head camera, not the object's "
        "centre or top (a fingertip sent there ends at that surface, not pressed into it). With ego_camera among several "
        "views the report gives both the triangulated and the depth point and how far apart they are. "
        "Returns the triangulated point in the robot base frame (metres), the reprojection error in each view, "
        "and whether the two rays agree. Stores it under `name` for later reference. "
        "With `plane` (a plane you know the point lies on: a horizontal plane at a base-frame height, e.g. a rim or a "
        "table-top edge measured earlier, or any plane by a point and a normal) each view's pixel is turned into the "
        "point where that pixel's view ray meets the plane, in any camera, the wrist cameras included (they have no "
        "depth of their own); then `views` may hold up to 12 pixels (each its own point, stored as name_1, name_2, ...), "
        "and with three or more the report also fits the circle through them in that plane (centre, stored as `name`, "
        "diameter, each point's residual). Each point comes with the ray's angle to the plane and how far one pixel, "
        "and one mm of plane error, move it. The result is exact only if the pixel really shows a point of that plane. "
        "Nothing moves."
    ),
    "input_schema": _obj({
        "name": {"type": "string", "description": "a short name for the point, e.g. corn_far_centre"},
        "views": {"type": "array", "minItems": 1, "maxItems": 12, "description": (
            "the same point in 2-3 cameras, or once in ego_camera (depth); with `plane`: 1-12 pixels, each "
            "intersected with the plane on its own (they need not be the same point)"),
                  "items": _obj({"camera": {"type": "string", "enum": CAMERAS},
                                 "pixel": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}})},
        "plane": {**_obj({"height_m": {"type": ["number", "null"], "description": (
                              "a horizontal plane at this base-frame z (m); null when point and normal are given")},
                          "point": {"type": ["array", "null"], "items": {"type": "number"}, "maxItems": 3,
                                    "description": "[x, y, z] a point of the plane (base frame, m); null with height_m"},
                          "normal": {"type": ["array", "null"], "items": {"type": "number"}, "maxItems": 3,
                                     "description": "[a, b, c] the plane's normal (base frame); null with height_m"}},
                         "a known plane the marked pixels lie on: each view ray is intersected with it; null for none. "
                         "Each point is then where the pixel's view ray meets the plane: exact only if that pixel really "
                         "shows a point lying on that plane (a pixel on something above or below it lands "
                         "mm_per_mm_plane_error mm off per mm, the lower ray_to_plane_deg the more); mm_per_px is how far "
                         "one pixel of marking error moves it on the plane; the camera's calibration adds its own error"),
                  "type": ["object", "null"]},
    }),
}

SCAN_SCENE = {
    "name": "scan_scene",
    "description": (
        "Segment and measure everything the head camera sees standing on the work area. Each object gets an id "
        "(#1, #2, ...) kept across scans for an object found where it was; the report gives each one's centre, its "
        "upright frame (footprint axes, extents, height, turn), its thinnest free-3D axis, its bottom height and the "
        "quality of the measurement, and what changed since its last measurement (new / moved / same place); objects "
        "not found again are listed. An overlay with the ids is attached to the next observation. The harness runs "
        "one scan before your first decision. Sizes come from the surfaces the head camera sees. Nothing moves."
    ),
    "input_schema": _obj({}),
}

MEASURE_OBJECT = {
    "name": "measure_object",
    "description": (
        "Measure an object, or a part of one (an opening, a face, an edge), closely. `pixels`: one to five points ON "
        "it in the current ego_camera image (well inside it, not on an edge or a shadow); or `object_id` of a scanned "
        "object (the harness prompts on where it was last seen). The image is segmented (three candidate masks; the "
        "report and an overlay attached to the next observation show them, `candidate` picks another), and its "
        "depth points give its centre, its free-3D axes (longest, middle, thinnest) with extents, an upright frame "
        "(one axis vertical, the footprint from above), its top and bottom height over the table, an open "
        "container's rim when it has one, and the quality of the measurement; when a hand is within 10 cm, also where "
        "the object's centre is from that hand's reference point along the hand's axes and the angles between the "
        "object's axes and the posture axis. `points`: two or more located points (`locate`) instead or as well: the "
        "direction and length between two, or the plane through three or more (e.g. an opening's direction). "
        "`name` names the object (shown in every later report; \"\" keeps its id only). In a wrist camera "
        "(`camera`), which has no depth of its own, the 3D comes from the head camera's depth inside the wrist mask when "
        "the head camera sees the object, else from two wrist views of the same name taken from hand positions at least "
        "3 cm apart (the first such call keeps its view and reports only the direction); the report says which. "
        "What the head camera's depth gives: only the surfaces facing it (the far side is not seen). An object a few "
        "centimetres "
        "across or smaller has few pixels and depth points, some on the table around it (the report says so; two wrist "
        "views from close up measure it better); on a thin or slanted object the depth points may all lie on the side "
        "facing the camera, the centre off by up to its width (`thin_or_slanted`; `locate` with `plane` measures a "
        "point of it from a wrist camera). Nothing moves."
    ),
    "input_schema": _obj({
        "name": {"type": "string", "description": "a short name, e.g. bread; \"\" for none"},
        "camera": {"type": ["string", "null"], "enum": ["ego_camera", "wrist_left", "wrist_right", None],
                   "description": "where `pixels` are (null = ego_camera)"},
        "pixels": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                   "maxItems": 5, "description": "[[u, v], ...] on the object in that camera's image, or []"},
        "object_id": {"type": "integer", "description": "a scanned object's id to measure again (0: none, use pixels)"},
        "points": {"type": "array", "items": {"type": "string"}, "maxItems": 6,
                   "description": "located point names, or []"},
        "candidate": {"type": "integer", "description": "0: the best mask containing your pixels; 1-3: that candidate"},
    }),
}

_ASSUME = {"type": "array", "maxItems": 3, "description": (
    "optional, for this call's clearance report only: measured objects or located points you assume stay fixed to a "
    "hand's palm during this motion (from where their latest measurement or `locate` put them; they follow the palm "
    "and wrist, not the fingers: a finger or posture change in the same call does not move them); the report says "
    "where each would end; [] for none"),
           "items": _obj({"object": {"type": "string",
                                     "description": "a measured object's name or #id, or a located point's name"},
                          "fixed_to": {"type": "string", "enum": ["left_hand", "right_hand"]}})}
#: the same field in the other motion tools, described once in move_palm
_ASSUME_SHORT = {**_ASSUME, "description": "as move_palm's `assume` (objects or located points assumed fixed to a "
                                           "hand's palm, for this call's clearance report only); [] for none",
                 "items": _obj({"object": {"type": "string"}, "fixed_to": {"type": "string", "enum": ["left_hand", "right_hand"]}})}


def _without_descriptions(schema: Any) -> Any:
    """A copy of a schema with its field descriptions left out (structure, types, enums and limits kept)."""
    if isinstance(schema, dict):
        return {k: _without_descriptions(v) for k, v in schema.items() if k != "description"}
    if isinstance(schema, list):
        return [_without_descriptions(v) for v in schema]
    return schema


_VIA = {"type": ["array", "null"], "maxItems": 6, "description": (
    "points the reference point passes through, in order, before the target (straight segments between them); [] or "
    "null for a straight line"),
        "items": _obj({"at": {"type": "array", "items": {"type": "number"}, "maxItems": 3,
                              "description": "[x, y, z] metres, base frame (absolute); [] when `by` is given"},
                       "by": {"type": "array", "items": {"type": "number"}, "maxItems": 3,
                              "description": "[dx, dy, dz] metres, base frame, from where the reference point starts "
                                             "(relative); [] when `at` is given"},
                       "rotate_deg": {"type": "array", "items": {"type": "number"}, "maxItems": 3,
                                      "description": "[] = the hand turns evenly on the way; or the turn from the start "
                                                     "orientation reached here (rotation vector, degrees; in the frame "
                                                     "`rotate_frame` names)"}})}
_SHAPE = {**_obj({"posture": {"type": "string", "description": "a library posture to change to on the way, or none"},
                  "value": {"type": "number", "description": "its parameter as in set_hand_shape (0 for postures without one)"}},
                 "the fingers change to this posture along the way (their collision-free route); `to`, `via` and the "
                 "reference then mean the NEW posture's reference point; null (or posture none) keeps the posture"),
          "type": ["object", "null"]}
# points of the hand: `<finger>_<part>` (tip / pad / distal / middle /
# proximal phalanx centre) and `<finger>_<joint>` (the joint's centre, joints named as the state names them)
_HAND_POINTS = list(_g.HAND_POINTS)
_ANY_POINT = [*_HAND_POINTS, *_g.OTHER_HAND_POINTS]
_REFERENCES = ["posture", "approach", "press", "tip_midpoint", "thumb_tip", "index_tip", "palm_centre", "tcp", "midpoint", "between",
               "weighted",
               *[p for p in _HAND_POINTS if p not in ("thumb_tip", "index_tip")]]
_REFERENCE_DESC = (
    "which point of the hand goes to the target (and the hand turns about): posture = the current posture's own point "
    "(see the tool description); approach = the open posture's stand-off point; press = the point posture's pressing point "
    "(on the index fingertip, between its pad and its very end); tip_midpoint = between the thumb and "
    "index fingertips; thumb_tip, index_tip; palm_centre = the centre of the palm surface; tcp = the wrist flange point; "
    "a point of a finger, <finger>_<part> with finger thumb / index / middle / ring / little and part tip (the very "
    "end), pad (the centre of the pad), distal / middle / proximal (the centre of that phalanx on its axis) or a joint "
    "(its centre; thumb cmc_flex / cmc_abd / mcp / ip, the other fingers mcp_flex / mcp_abd / pip / dip), all for the "
    "fingers as they are now; midpoint = the midpoint of the two `reference_points`; between = the point "
    "`reference_fraction` of the way from the first reference point to the second; weighted = the weighted mean of "
    "two to five `reference_points` (`reference_weights`, e.g. three fingertips with weights 1, 1, 1 = their centre). "
    "`reference_offset` then shifts whichever point (along the hand's axes, or a base-frame vector with "
    "`reference_offset_frame` base)")
_POINT_PAIR = {"type": ["array", "null"], "items": {"type": "string", "enum": _ANY_POINT}, "minItems": 0, "maxItems": 2}
_REF_POINTS = {"type": ["array", "null"], "items": {"type": "string", "enum": _ANY_POINT}, "minItems": 0, "maxItems": 5,
               "description": "with reference midpoint or between: the two hand points, e.g. [\"thumb_pad\", "
               "\"index_middle\"]; with weighted: two to five; null otherwise"}
_REF_WEIGHTS = {"type": ["array", "null"], "items": {"type": "number"}, "maxItems": 5, "description": (
    "with reference weighted: one weight per reference point; the point is the weighted sum divided by the sum of the "
    "weights (which must not be 0; negative weights reach beyond the points); null otherwise")}
_REF_OFFSET_FRAME = {"type": ["string", "null"], "enum": ["hand", "base", None], "description": (
    "the frame of reference_offset: hand (default) = along thumb side, palm normal, finger direction; base = a "
    "base-frame vector [x, y, z], fixed to the hand as it points now (it then turns with the hand)")}
_REF_FRACTION = {"type": ["number", "null"], "description": "with reference between: t in a + t (b - a), a and b the two "
                 "reference_points (0 = a, 1 = b, 0.5 = the midpoint; values outside 0..1 lie on the line beyond them); "
                 "null otherwise"}
_REF_OFFSET = {"type": ["array", "null"], "items": {"type": "number"}, "maxItems": 3, "description": (
    "metres added to the chosen reference point: by default [a, b, c] along the hand's own axes (the three the state "
    "reports under Orientation): a toward the thumb side, b out of the palm (palm normal), c along the finger "
    "direction; with reference_offset_frame base a base-frame vector. The offset is fixed to the hand (it turns with "
    "it). E.g. palm_centre with [0, 0.03, 0] = 3 cm out from the palm. null or [] for none")}
_REF_AT = {"type": ["number", "null"], "description": (
    "only with reference posture: a value of the posture's parameter (opening mm, diameter mm or closure), inside its "
    "range. The reference point is then taken where it WILL BE once the posture is at that value, and the hand, its "
    "shape unchanged, is placed so that this point reaches the target (the fingers do not move; close_hand closes "
    "them). A posture's reference point at the value the fingers stand at now (an open or preshaped hand) and at the "
    "value they will close to are not the same point: the system prompt gives how far each contact posture's "
    "reference moves while it closes, and every move_palm with reference posture and no reference_at reports "
    "`reference_by_value`: where the reference lies at other values of the parameter, relative to the one it uses "
    "(from the posture library, on the hand model). Orient axes "
    "(posture_axis, contact_face_normal, contact_finger_direction, ...) keep meaning the shape now; the report's "
    "`reference_at` gives the reference at the value now and at this value (base frame, start and planned end), the "
    "shift between them and how far those axes would turn by that value. With shape_on_the_way: a value of the new "
    "posture. null = the reference at the value now")}
_AXES = ["posture_axis", "palm_normal", "finger_direction", "thumb_side", "points", "hand_vector"]


def _contact_vector_names() -> list[str]:
    """The library's contact axes (Posture.CONTACT_VECTORS, contact_finger_direction, contact_face_normal)."""
    try:
        from we_robot.hands.library import Posture

        return list(getattr(Posture, "CONTACT_VECTORS", ()))
    except Exception:  # noqa: BLE001
        return ["contact_finger_direction", "contact_face_normal"]


_AXES = _AXES + [k for k in _contact_vector_names() if k not in _AXES]


def _library_axis_names() -> list[str]:
    """The further named axes the posture library gives its postures (beyond each one's first, the posture axis), so a
    posture added or renamed in the library is offered without a fixed list here."""
    try:
        from we_robot.hands.library import PostureLibrary

        lib = PostureLibrary.load()
        out = []
        for n in lib.names():
            for k in list(((lib.get(n).axes or {}).get("right") or {}))[1:]:
                if k not in out:
                    out.append(k)
        return out
    except Exception:  # noqa: BLE001 - the fixed axes only
        return []


_POSTURE_NAMED_AXES = [k for k in _library_axis_names() if k not in _AXES]


def _library_first_axis_names() -> list[str]:
    """Each posture's own axis by the name the system prompt gives it (object_axis, bar_axis, pinch_axis, ...): accepted
    as another name for posture_axis."""
    try:
        from we_robot.hands.library import PostureLibrary

        lib = PostureLibrary.load()
        out = []
        for n in lib.names():
            ks = list(((lib.get(n).axes or {}).get("right") or {}))
            if ks and ks[0] not in out:
                out.append(ks[0])
        return out
    except Exception:  # noqa: BLE001
        return []


_POSTURE_FIRST_AXES = [k for k in _library_first_axis_names() if k not in _AXES and k not in _POSTURE_NAMED_AXES]
_AXES = _AXES + _POSTURE_NAMED_AXES + _POSTURE_FIRST_AXES
_AXIS_DESC = ("the hand axis to turn: posture_axis = the posture's own axis, the first axis the system prompt lists "
              "for it (contact postures: from the thumb's contact point to the opposing contact points' centre; power: "
              "the cylinder axis; rim: the circle's normal; hook: the bar axis; point: the "
              "pointing direction; flat: the normal of its palm-side support surface, palm heel and finger pads; sphere has "
              "none); palm_normal = out of the "
              "palm; finger_direction = from the wrist along the fingers; thumb_side = across the palm toward the "
              "thumb; points = from the first `axis_points` hand point to the second (for the fingers as they will "
              "be); hand_vector = any fixed direction of the hand, `axis_vector` [a, b, c] along thumb side, palm "
              "normal and finger direction; contact_finger_direction = the way the posture's contact fingers point at its current opening, always perpendicular to contact_face_normal (pinch_side / lateral: also to the index finger's contact segment, which lies level when it points straight down; the system prompt gives each posture's remaining height differences) (contact postures and rim); pointing it straight down is the usual choice for taking an object from the table, the one checked on the robot for every pinch posture, but not required; "
              "contact_face_normal = the mean normal of the opposed contact faces at the current opening (contact "
              "postures), pointing from the thumb's face toward the opposing ones (the posture axis when the faces are "
              "parallel): aim it along the normal of the object face the thumb will press"
              + ("; " + ", ".join(_POSTURE_NAMED_AXES) + " = a further axis of the current posture by that name (the "
                 "system prompt lists each posture's axes)" if _POSTURE_NAMED_AXES else "")
              + ("; " + ", ".join(_POSTURE_FIRST_AXES) + " = the current posture's own axis by the name the system "
                 "prompt gives it (the same as posture_axis)" if _POSTURE_FIRST_AXES else ""))
_ORIENT_PROPS = {"axis": {"type": "string", "enum": _AXES, "description": _AXIS_DESC},
                 "axis_points": {**_POINT_PAIR, "description": "with axis points: the hand axis runs from the first "
                                 "hand point to the second (e.g. [\"thumb_pad\", \"index_pad\"]); null otherwise"},
                 "axis_vector": {"type": ["array", "null"], "items": {"type": "number"}, "maxItems": 3,
                                 "description": "with axis hand_vector: [a, b, c] along thumb side, palm normal, finger "
                                 "direction (e.g. [0, 0.5, 0.87] = the finger direction tilted 30 deg out of the palm); "
                                 "null otherwise"},
                 "to": _vec3("the direction (base frame) the axis should point along: any vector, e.g. an object's axis "
                             "from measure_object or one you compute", nullable=False),
                 "then_axis": {"type": "string", "enum": ["none", *_AXES],
                               "description": "a second hand axis to aim (same choices as axis), or none"},
                 "then_axis_points": {**_POINT_PAIR, "description": "with then_axis points: from the first hand point to "
                                      "the second; null otherwise"},
                 "then_axis_vector": {"type": ["array", "null"], "items": {"type": "number"}, "maxItems": 3,
                                      "description": "with then_axis hand_vector: [a, b, c] as axis_vector; null otherwise"},
                 "axis_tilt_deg": {"type": ["number", "null"], "description": (
                     "optional: the chosen axis turned this many degrees about `axis_tilt_about` before it is aimed "
                     "(right-handed), e.g. the line from thumb_pad to index_pad tilted 15 deg; null for none")},
                 "axis_tilt_about": {"type": ["array", "null"], "items": {"type": "number"}, "maxItems": 3,
                                     "description": "with axis_tilt_deg: the direction to turn about, fixed in the hand, "
                                     "[a, b, c] along thumb side, palm normal, finger direction; null otherwise"},
                 "then_to": {"type": "array", "items": {"type": "number"}, "minItems": 0, "maxItems": 3,
                             "description": "its direction [x, y, z] (empty when then_axis is none)"},
                 "then_axis_tilt_deg": {"type": ["number", "null"], "description": "as axis_tilt_deg, for then_axis"},
                 "then_axis_tilt_about": {"type": ["array", "null"], "items": {"type": "number"}, "maxItems": 3,
                                          "description": "as axis_tilt_about, for then_axis"}}
_ROTATE_FRAME = {"type": ["string", "null"], "enum": ["base", "hand", None], "description": (
    "the frame of `rotate_deg` (and of each via's rotate_deg): base (default) = a rotation vector in the robot base "
    "frame; hand = its components along the hand's axes now, [thumb side, palm normal, finger direction] (e.g. [0, 0, "
    "20] = turn 20 deg about the finger direction). Either way the turn is right-handed about the vector's direction "
    "by its length in degrees")}
_STOP_ON_CONTACT = {"type": "boolean", "description": (
    "true: stop as soon as the arm stops following its command (something holds the hand: `stopped_on_contact`; a "
    "joint at its limit: `stopped_at_joint_limit`); false: keep going and report `ended_short` if it did not arrive")}

_ALLOW_SWING = {"type": ["boolean", "null"], "description": (
    "true: accept a way on which the arm changes its posture (joints turning a long way) so that the hand leaves the "
    "straight way by more than 3 cm; null/false: such a way is refused with what would happen")}

MOVE_PALM = {
    "name": "move_palm",
    "description": (
        "Move one hand so that its REFERENCE POINT reaches a target: in a straight line, or along `via` points "
        "(straight segments), turning about the reference point on the way. `reference` chooses the point: \"posture\" "
        "(the usual choice) = the current posture's grasp reference (contact postures, those the system prompt lists "
        "with contact points: between the thumb's contact point and the opposing ones' centre at the current "
        "opening; point: the index fingertip; open/power: the palm pocket / the wrapped cylinder's axis; "
        "sphere: the ball's centre; rim: the circle's centre; flat: the palm surface's centre; hook: "
        "the centre of the bar it holds at its closure; each computed on the hand model, see the system prompt; no "
        "posture: between the thumb and "
        "index fingertips); \"approach\" = the open posture's stand-off point beyond the fingertips; \"press\" = the "
        "point posture's pressing point on the index fingertip, between its pad and its very end; \"tip_midpoint\", "
        "\"thumb_tip\", \"index_tip\", \"palm_centre\", \"tcp\" (the reference sheet image shows them); ANY point of a "
        "finger (its tip, pad, phalanx centres or joints, e.g. \"index_pip\", \"thumb_pad\"); \"midpoint\" or "
        "\"between\" of two such points (`reference_points`, `reference_fraction`), or a \"weighted\" mean of two to five "
        "(`reference_weights`); and any of these shifted by `reference_offset` (along the hand's axes, or a base-frame "
        "vector), so any point fixed to the hand can be the reference; with \"posture\", `reference_at` takes the "
        "posture's reference where it will be at another value of its parameter (the hand keeps its shape). The finger points "
        "move with the fingers. Give exactly one of `to` (absolute, base frame, metres), "
        "`to_point` (a located point; `by` then offsets it) or `by` alone (relative). `rotate_deg` turns the hand (rotation "
        "vector, degrees; base frame, or the hand's own axes with `rotate_frame` hand); `orient` turns a hand axis (a "
        "named one, the line through two hand points, or any vector fixed in the hand, optionally tilted by an angle "
        "about a hand direction) onto any direction you give (and "
        "a second one as close as it can). `approach` makes the last part a straight line along a direction you choose. "
        "`via` points are absolute (`at`) or relative to the start (`by`). `shape_on_the_way` "
        "changes the posture while the arm moves. The harness turns this into one joint path and checks it against "
        "the ROBOT only (the table, the robot itself, the two arms, joint limits, reach, the station limits: those "
        "refuse); it never goes around anything. Every motion report has a `clearance` section: how close each part "
        "of the robot (and anything you `assume` moves with a hand) comes to what the head camera sees — information "
        "with errors, for you to judge. `dry_run` returns the plan and that report without moving. With "
        "`stop_on_contact` the motion stops early when the arm stops following (`stopped_on_contact`; "
        "`stopped_at_joint_limit`: a joint at its limit; `ended_short`: without stop_on_contact, or the reference point ending outside the arrival tolerance; "
        "`arrived` is judged on the reference point, `error_mm` says how far it ended from its target). The arm is compliant: "
        "a hand meeting the table or a light object often slides on rather than stalling the arm, so that stop may not "
        "fire; `until_blocked_mm` instead moves along the way in steps of that size, measuring each, and stops at the "
        "first steps the hand does not follow (two in a row moving less than half of each: something holds the hand), "
        "reporting where that happened (`blocked`). After the contact the arm keeps its last command (about two steps "
        "past the contact: the step that met it and the one that confirmed it) and nothing moves back; "
        "with `press_mm` it is held that far past the contact point straight along the way (never behind that command) "
        "(`after_contact` in words, `hold` in numbers). After a stop (`stopped_on_contact`, `stopped_at_joint_limit`, "
        "`ended_short`) the arm keeps its last command, so it keeps pressing on what stopped it; `after_stop` says how "
        "far and in which direction the command still is past the arm. To ease off, move the hand back a few mm "
        "(`by`) or set the arm joints. Turning the hand (`rotate_deg`, or an `orient` turning 30 deg or more) adds "
        "`wrist_turn`: each wrist joint (J5-J7) and arm joint (J1-J4) [start, end, change, largest change on the way] in "
        "deg from the planned path, the wrist joints' limits, and `flags` for a wrist joint ending within 20 deg of its "
        "limit (J7: of what the coupled wrist allows at that J6) or turning more than 120 deg (a wrist turned far twists "
        "the hand's cable). A `rotate_deg` of 90 deg or more, or a flagged `orient`, also gets `other_way`: the same end "
        "orientation reached in the opposite sense (its `rotate_deg`, base frame, e.g. +270 for -90), planned and "
        "checked the same way, with its joint turns, or why it is not reachable; choosing between them is yours. A "
        "`rotate_deg` longer than 180 deg turns the long way round, as given. A relative `by` after a move that arrived (nothing "
        "moved since) is added to that move's target, so the arm's holding error of a few millimetres does not add up "
        "(the report's `by_from` says which base was used). "
        "Reaching a pose usually takes several moves with a look and a correction in between, not one move solved for "
        "the final pose: approaching, carrying, turning, placing and going around things all go in stages, e.g. turning "
        "the hand where there is room before moving on, then closing in. A straight way that turns the hand while it "
        "moves can pass poses the arm cannot hold even when the end pose is reachable: a refusal says which part of the "
        "way fails and whether the end pose itself is reachable, and when only the way fails the harness tries a staged "
        "way by itself (up, turn, over, down; the report's `path` says so; checked like any path). The arm's joints are "
        "kept continuous along the way; a way on which the arm would change its posture so much that the hand leaves "
        "the straight way by more than 3 cm is refused unless `allow_arm_swing` is true. Returns where the "
        "reference point ended and why it stopped."
    ),
    "input_schema": _obj({
        "hand": _HAND,
        "reference": {"type": "string", "enum": _REFERENCES, "description": _REFERENCE_DESC},
        "reference_points": _REF_POINTS,
        "reference_fraction": _REF_FRACTION,
        "reference_weights": _REF_WEIGHTS,
        "reference_offset": _REF_OFFSET,
        "reference_offset_frame": _REF_OFFSET_FRAME,
        "reference_at": _REF_AT,
        "to": _vec3("absolute target of the reference point [x, y, z] in metres, or null"),
        "to_point": {"type": ["string", "null"], "description": "a located point's name as the target, or null"},
        "by": _vec3("relative displacement [dx, dy, dz] in metres: from where the reference point is now (after a "
                    "move_palm that arrived, with nothing moved since: from that move's target), or, with "
                    "`to_point`, from that point (an offset); or null"),
        "rotate_deg": _vec3("rotation vector in degrees about the reference point (frame: `rotate_frame`): the hand "
                            "turns right-handed about its direction by its length, the long way round when longer than "
                            "180 (the report's `wrist_turn.other_way` gives the opposite sense of a turn of 90 or more); "
                            "or null"),
        "rotate_frame": _ROTATE_FRAME,
        "orient": {"type": ["object", "null"], "description": "instead of rotate_deg: turn the hand (about the reference "
                   "point) so that this hand axis points along `to`; with then_axis none, the turn about `to` is chosen by "
                   "the harness: the one the arm reaches closest to its working posture and away from its joint limits; "
                   "with `then_axis`, the turn "
                   "about `to` brings a second hand axis as close as it can to `then_to` (exactly when the two "
                   "directions are perpendicular); or null",
                   "properties": _ORIENT_PROPS, "required": list(_ORIENT_PROPS), "additionalProperties": False},
        "approach": {"type": ["object", "null"], "description": "pass the point distance_m back from the target along "
                     "`from` (direction from the target toward where the hand comes in; [0,0,1] = from above), then "
                     "straight in; or null",
                     "properties": {"from": _vec3("base-frame direction", nullable=False),
                                    "distance_m": {"type": "number", "description": "how far back the approach point is, e.g. 0.05"}},
                     "required": ["from", "distance_m"], "additionalProperties": False},
        "via": _VIA,
        "shape_on_the_way": _SHAPE,
        "assume": _ASSUME,
        "stop_on_contact": _STOP_ON_CONTACT,
        "until_blocked_mm": {"type": ["number", "null"], "description": (
            "null: one smooth motion; a step size in mm (0.5..10, e.g. 2): move along the same way in steps of that size "
            "and stop at the first step the hand does not follow (something holds it), e.g. to bring something down "
            "until it rests on the table or fingertips until they meet it; the robot checks still apply (a way the "
            "checks end early is flown only that far, said in `cut_short`)")},
        "press_mm": {"type": ["number", "null"], "description": (
            "with until_blocked_mm, after the contact: the arm is held this far past the contact point straight along "
            "the way (mm, 0..10), nothing sideways, never behind the arm's last command; null or 0 = the arm keeps its last "
            "command (it stays as it met the contact)")},
        "allow_arm_swing": _ALLOW_SWING,
        "dry_run": {"type": "boolean", "description": "true: plan, check and report the whole motion; nothing moves"},
    }),
}

_PALM_SPEC = _obj({
    "reference": {"type": "string", "enum": _REFERENCES, "description": "as move_palm reference"},
    "reference_points": _REF_POINTS,
    "reference_fraction": _REF_FRACTION,
    "reference_weights": _REF_WEIGHTS,
    "reference_offset": _REF_OFFSET,
    "reference_offset_frame": _REF_OFFSET_FRAME,
    "reference_at": {**_REF_AT, "description": "as move_palm reference_at (null = the value now)"},
    "to": _vec3("absolute target of this hand's reference point [x, y, z], metres; or null with `to_point` or `by`"),
    "to_point": {"type": ["string", "null"], "description": "a located point's name as the target (`by` then offsets "
                 "it), or null"},
    "by": _vec3("relative displacement [dx, dy, dz] in metres from where this hand's reference point is now (or, with "
                "`to_point`, from that point); or null"),
    "via": _VIA,
    "rotate_deg": {"type": ["array", "null"], "items": {"type": "number"}, "maxItems": 3,
                   "description": "[] or null, or a rotation vector in degrees about the reference point (frame: "
                                  "`rotate_frame`)"},
    "rotate_frame": _ROTATE_FRAME,
    # Accept null for approach, as in move_palm. The executor treats it like an empty approach.
    "orient": _nullable(_obj({**_ORIENT_PROPS, "axis": {"type": "string", "enum": ["none", *_AXES],
                                              "description": "as move_palm orient axis; none = no orient"},
                    "to": {"type": "array", "items": {"type": "number"}, "maxItems": 3, "description": "direction, [] when axis is none"}},
                   "as move_palm orient; axis none (or null) = no orient")),
    "approach": _nullable(_obj({"from": {"type": "array", "items": {"type": "number"}, "maxItems": 3},
                                "distance_m": {"type": "number", "description": "0 = no approach point"}},
                               "as move_palm approach; null or distance 0 = no approach point")),
    "shape_on_the_way": _SHAPE,
})

MOVE_BOTH = {
    "name": "move_both",
    "description": (
        "Move BOTH hands in one motion: each hand's reference point to its own target (as move_palm: any reference "
        "point, `to` / `to_point` / `by`, via, rotate_deg in base or hand frame, orient, approach and shape_on_the_way "
        "per hand); the two arms start together and arrive together. Checked as "
        "one motion (the two arms against each other at the same moments, the table, each arm against itself, joints, "
        "reach, station limits: those refuse); the `clearance` report covers both hands and anything you `assume`. "
        "`dry_run` returns the plan and the report without moving."
    ),
    "input_schema": _obj({
        # each hand's fields are move_palm's, described there once
        "left": {**_without_descriptions(_PALM_SPEC), "description": "the left hand's motion: move_palm's fields "
                 "(reference ... shape_on_the_way), each meaning what move_palm's description says"},
        "right": {**_without_descriptions(_PALM_SPEC), "description": "the right hand's motion, as `left`"},
        "assume": _ASSUME_SHORT,
        "stop_on_contact": _STOP_ON_CONTACT,
        "allow_arm_swing": _ALLOW_SWING,
        "dry_run": {"type": "boolean", "description": "true: plan, check and report the whole motion; nothing moves"},
    }),
}

def _hook_stage() -> tuple[str, str]:
    """(thumb stage start, closed end) of the hooks as the library gives them."""
    try:
        from we_robot.hands.library import PostureLibrary

        lib = PostureLibrary.load()
        for n in lib.names():
            p = lib.get(n)
            if p.thumb_stage_from() is not None:
                return f"{p.thumb_stage_from():g}", f"{p.range('right')[1]:g}"
    except Exception:  # noqa: BLE001
        pass
    return "1.2", "1.5"


_TS, _TS_END = _hook_stage()

SET_HAND_SHAPE = {
    "name": "set_hand_shape",
    "description": (
        "Set one hand to a posture from the hand's posture library. `value` is the posture's parameter: the opening "
        "in millimetres for the contact postures (the free space between the contact surfaces along the grasp axis, on "
        "the hand model), closure for the hooks (0 = nearly straight; the system prompt gives each range and where only "
        "the thumb moves), null for fixed postures (open, flat, point), and for the diameter "
        "postures (power, sphere, rim) the OBJECT'S DIAMETER in millimetres: the fingers open wider than it (by "
        "the posture's preshape) and the reference point becomes that of an object of that diameter, then "
        "`close_hand` with that diameter as target closes onto it. The postures, their ranges and what each "
        "parameter means are listed in the system prompt. The wrist holds still; the fingers move along a route on which they do not touch each "
        "other. Each posture has its own reference point, so the hand's reference point moves to the new "
        "posture's (the state and the report give where it is now). Before anything moves, the whole change is "
        "checked kinematically (fingertips above the table, fingers not touching each other); a failing check "
        "refuses it and says why. `dry_run` true only returns that plan (finger route, lowest fingertip, "
        "clearances) without moving. It moves the fingers straight to the value, with no contact detection: a value "
        "smaller than what lies between the fingers keeps pressing on it (and on whatever else is in the way) with the "
        "fingers held back from their command; `close_hand` is the tool that closes in steps and stops where the "
        "fingers meet something. Returns where the reference point ended up, the thumb-index fingertip distance, "
        "for a contact posture its opening measured and commanded (both from joints on the hand model: a real "
        "contact can differ), and which fingers did not reach their command."
    ),
    "input_schema": _obj({"hand": _HAND, "posture": {"type": "string"}, "value": {"type": "number", "description": (
                          "the posture's parameter: opening mm, diameter mm or closure, as listed for each posture; 0 "
                          "for postures without one (open, flat, point)")},
                          "assume": _ASSUME_SHORT, "dry_run": {"type": "boolean"}}),
}

CLOSE_HAND = {
    "name": "close_hand",
    "description": (
        "Close one hand along a posture of the library toward `target` (its parameter: opening mm for the contact "
        "postures, diameter mm for power / sphere / rim, closure for the hooks; fixed postures have none and are "
        "refused), in small steps, until every closing finger has stopped against something "
        "(`all_closing_fingers_stopped`, `stopped_at`) or the target is reached. Once all have stopped the command "
        "stops advancing (it does not run on to the target): the hand keeps the command of the step at which they "
        "stopped, or `squeeze_mm` further closed than that command; `summary` says where it stopped (command and "
        "measured), what the squeeze did and what the hand holds. close_hand only closes: a target more open than the "
        "command the hand holds in this posture is refused (nothing moves; set_hand_shape opens). Where it starts "
        "(`start_from`): tighter (the default) = the tighter of the posture's held command and the measured "
        "opening, command = the held command, measured = the measured opening (the report's `before_closing` gives "
        "all three and which was used; `released_first` when measured opened the command first). After the fingers "
        "were set directly (set_hand_joints / move_fingertip) the "
        "held command is the posture's command before that (or the posture value nearest the command), never the "
        "posture's widest, and each joint set apart from the posture keeps that change through the closing "
        "(`kept_finger_changes`). A finger has stopped (`finger_stops` names the rule) when on two steps in a row "
        "either its main flexion joints lag the command by at least 6 deg with the lag growing while the finger "
        "follows less than 70% of the commanded motion (lag rule: an object resisting gradually, the finger creeping "
        "on), or it, or its contact point toward the opposing ones, moves less than 40% of its commanded travel "
        "(travel rule); with more than two closing fingers, a finger that did not move in the last two steps counts "
        "with the stopped ones. When the measured opening (a wrap: its measured diameter) stops changing over "
        "two steps while it stands more than a step wider than commanded, all closing fingers count as stopped. Before "
        "anything moves, the closing path is checked against the table with the hand where it is "
        "(`before_closing.lowest_finger_part_over_table_cm`; a `table_warning` when a finger part would go below the "
        "surface; the closing goes no further than the floor of the other finger motions, `target_limited`). A wrap (power, sphere, rim) closed to the object's own diameter only comes "
        "onto its surface: no finger is held back enough to be judged stopped (`light_contact` lists fingers held back "
        "a little). A finger that stops before the others is commanded on with them. A target outside the posture's "
        "range is clipped to it and `target_note` says so; after direct finger changes `effective_target` gives what the "
        "closing command amounts to on the hand model. The hooks (hook, hook_index, hook_index_middle) close in two "
        f"stages: the hooking fingers from 0 to the thumb stage's start (closure {_TS}), then only the thumb (to "
        f"{_TS_END}); `target` applies to the hooking fingers (a target past {_TS} closes them to {_TS}), and the thumb "
        "stays where it is "
        "unless `thumb` is true: then, once the fingers have stopped against something or reached their target, the "
        "thumb alone follows its stage in steps of 0.05, judged like a closing finger, and holds where it stopped "
        "(`thumb_stage`; `squeeze_mm` then also takes the thumb tip that many mm further along its stage). A hook's "
        "hold, once its closing ends (and again after the thumb stage), is commanded at most 8 deg past where each "
        "closing joint measures (plus any squeeze asked) and never behind it: the fingers keep pressing the same way, "
        "only less, nothing opens (`hold_eased`, `thumb_hold_eased`). "
        "Unlike set_hand_shape, which commands a value directly without watching for contact, close_hand stops where "
        "the fingers meet something. Returns every step's command and measurement, "
        "each finger's stop (`finger_stops`), the final opening (contact postures: between the contact surfaces, from "
        "the measured joints on the hand model; also the thumb-index fingertip distance), and what a squeeze did (`squeezed`: the command, the "
        "measured opening before and after, how far each finger moved, or why it was not done). Fingers stopping does "
        "not show that the object is "
        "between them or held. `both`: the two hands close together with the same posture and target. No clearance "
        "report: the closing stops where the fingers meet something."
    ),
    "input_schema": _obj({
        "hand": {"type": "string", "enum": HANDS + ["both"], "description": "which hand, or both (they close together, "
                 "each stopping on its own)"},
        "posture": {"type": "string"},
        "target": {"type": "number", "description": "the posture's parameter to close toward: opening mm, diameter mm "
                   "or closure. How far below the object's own size it lies sets how hard the hand presses once the "
                   "fingers meet it when they are not judged stopped (the command then closes on to the target; once "
                   "all are judged stopped it holds the stop step plus squeeze_mm instead): e.g. a thin ring held with "
                   "the target ~10 mm under its size stayed, one closed to 0 slipped out; a strawberry needed 0 plus a "
                   "2 mm squeeze. Not more open than the command the hand holds now (refused)"},
        "squeeze_mm": {"type": "number", "description": "after all closing fingers stopped, hold the command this many "
                       "mm further closed than the command of the step at which they stopped, 0..15 (0 = that command). "
                       "Opening and diameter postures: mm of the posture's parameter. Hooks (closure has no mm): the "
                       "closure at which the closing fingertips are commanded this many mm further along their closing "
                       "path (the finger whose tip travels most; the report gives the closure)"},
        "start_from": {"type": "string", "enum": ["tighter", "command", "measured"], "description": (
            "where the closing starts: tighter (the usual: the more closed of the command and the measured opening; "
            "for diameter and closure postures the command), command (the posture's last command) or measured (the "
            "measured opening). measured with fingers held "
            "open by an object first RELEASES the command to the measured opening (the grip loosens before it closes "
            "again; a held pen fell; the report says `released_first`): to tighten a hand that "
            "already holds something keep tighter. measured is also the only start that accepts a target more open "
            "than the command (it closes no further than the measured opening)")},
        # A plain boolean keeps the strict schema within the grammar size limit.
        "thumb": {"type": "boolean", "description": (
            "hooks only (hook, hook_index, hook_index_middle): true = after the hooking fingers stop against something "
            f"or reach the target, the thumb alone runs its stage (from closure {_TS} toward {_TS_END}, or toward a "
            f"target past {_TS}), stopping where it meets something; false = the thumb stays where it is. Other "
            "postures: give false (it has no effect)")},
    }),
}

FINGER_NAMES = ["thumb", "index_finger", "middle_finger", "ring_finger", "pinky"]
_STOP_AT_CONTACT = {"type": "boolean", "description": (
    "true: a finger that stops following on the way (something blocks it) gets no further steps: it keeps the "
    "command of the step at which it stopped; false: every finger is commanded on to its target, so a blocked finger "
    "ends commanded beyond where it is and keeps pushing toward that command")}
_FINGER_POINTS = ["tip", "pad", "distal", "middle", "proximal", "cmc_flex", "cmc_abd", "mcp", "ip", "mcp_flex", "mcp_abd",
                  "pip", "dip"]

SET_HAND_JOINTS = {
    "name": "set_hand_joints",
    "description": (
        "Set hand joint angles directly (degrees). `finger` \"all\": `joints_deg` has all 20 (order: thumb cmc_flex, "
        "cmc_abd, mcp, ip; then index, middle, ring, little finger: mcp_flex, mcp_abd, pip, dip — the order the state "
        "lists them in). `finger` named: `joints_deg` has that finger's 4 and the others keep their command. With "
        "`relative` true the values are changes added to the joints' current command (`relative_to` command, the "
        "default: what the hand is told to hold) or to the measured joints (`relative_to` measured); e.g. 10 on "
        "index pip bends it 10 deg more. The fingers move from their command toward the new one; `stop_at_contact` "
        "says whether a finger that something blocks gets further steps. Values "
        "outside the joint limits are clipped and reported. The fingers move straight to the target in steps; the same "
        "check as a posture change runs first (whole robot over the table; how close fingers come to each other is "
        "reported). A finger that stops following its command on the way is reported (from which step, where its tip "
        "is, how far short): something blocks it. `dry_run` returns that check only."
    ),
    "input_schema": _obj({
        "hand": _HAND,
        "finger": {"type": "string", "enum": FINGER_NAMES + ["all"], "description": "one finger, or all"},
        "joints_deg": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 20,
                       "description": "20 angles (finger all) or 4 (one finger), degrees; changes when relative"},
        "relative": {"type": "boolean", "description": "true: joints_deg are changes (added to `relative_to`); "
                     "false: the angles themselves"},
        "relative_to": {"type": "string", "enum": ["command", "measured"], "description": (
            "with relative: what the changes are added to: command = the joints' current command; "
            "measured = the joints' measured angles")},
        "stop_at_contact": _STOP_AT_CONTACT,
        "assume": _ASSUME_SHORT,
        "dry_run": {"type": "boolean"},
    }),
}

MOVE_FINGERTIP = {
    "name": "move_fingertip",
    "description": (
        "Move a point of a finger to `target`: `point` is `tip` (the very end of the finger), `pad` (the centre of "
        "the pad, the soft side that touches a pinched object, about 1 cm back from the end), `distal` / `middle` / "
        "`proximal` (the centre of that phalanx) or one of the finger's joints (thumb cmc_flex / cmc_abd / mcp / ip; "
        "the other fingers mcp_flex / mcp_abd / pip / dip; their centre). `target` is an absolute point, or with "
        "`relative` true a displacement; in `frame` base (robot base frame, metres) or hand (components along the "
        "hand's axes now: thumb side, palm normal, finger direction; an absolute hand-frame point is measured from the "
        "palm centre, which the state gives). `also` moves more fingers in the same motion (each its own point and "
        "target, same `relative` and `frame`). `start_from` says where each named finger's point starts and its "
        "joints are solved from: command (the default) = the finger as it is commanded (if something blocks it, it "
        "stays commanded beyond where it is by about as much as before), measured = the finger where it is (its "
        "new command starts from there, so a push on something ends). The harness solves each named finger's joint "
        "angles (IK); the wrist and the fingers not named keep their command. A finger can only reach where its own 4 joints take it with the "
        "wrist where it is: otherwise the call is refused (nothing moves) with that finger's closest reachable point "
        "and which of its joints are at a limit. After the move a short closed loop corrects a point more than 2 mm "
        "off (the report says how far that pushed the command, `command_pushed_deg`). A finger that stops following "
        "on the way is reported, as in `set_hand_joints`."
    ),
    "input_schema": _obj({
        "hand": _HAND, "finger": {"type": "string", "enum": FINGER_NAMES},
        "point": {"type": "string", "enum": _FINGER_POINTS, "description": "which point of the finger moves"},
        "target": _vec3("[x, y, z] point, or [dx, dy, dz] with relative true, metres (frame: `frame`)", nullable=False),
        "relative": {"type": "boolean", "description": "true: target is a displacement from where the point is now"},
        "frame": {"type": "string", "enum": ["base", "hand"], "description": "base: robot base frame; hand: along "
                  "thumb side, palm normal, finger direction (absolute points from the palm centre)"},
        "start_from": {"type": "string", "enum": ["command", "measured"], "description": (
            "where each named finger starts and is solved from: command (the usual: its commanded joints, so a press "
            "the command holds is kept) or measured (its measured joints: a finger an object holds back is re-commanded "
            "where it measures, which releases its press on that object)")},
        "stop_at_contact": _STOP_AT_CONTACT,
        "also": {"type": "array", "maxItems": 4, "description": "more fingers moving in the same motion; [] for none",
                 "items": _obj({"finger": {"type": "string", "enum": FINGER_NAMES},
                                "point": {"type": "string", "enum": _FINGER_POINTS},
                                "target": _vec3("as target", nullable=False)})},
        "assume": _ASSUME_SHORT,
        "dry_run": {"type": "boolean"},
    }),
}

SET_ARM_JOINTS = {
    "name": "set_arm_joints",
    "description": (
        "Set one arm's 7 joint angles (J1..J7, degrees; the state lists the current ones and their limits are in "
        "the report when one is exceeded). The arm moves there in small joint steps, each checked like `move_palm` "
        "(whole robot over the table, the two arms apart, the arm against itself), and stops early if the arm stops "
        "following (contact or a joint limit). With `relative` true the 7 values are changes added to the measured "
        "joints. Returns the joints reached and the clearance report. `dry_run` returns the "
        "target hand pose, the check and the clearance report only."
    ),
    "input_schema": _obj({
        "hand": _HAND,
        "joints_deg": {"type": "array", "items": {"type": "number"}, "minItems": 7, "maxItems": 7,
                       "description": "J1..J7 in degrees (changes when relative)"},
        "relative": {"type": "boolean", "description": "true: changes added to the measured joints; false: the angles"},
        "assume": _ASSUME_SHORT,
        "dry_run": {"type": "boolean"},
    }),
}

GRIPPER = {
    "name": "gripper",
    "description": (
        "Use the hand as a parallel gripper: set the opening `width_mm` between the thumb tip and index fingertip. "
        "`close: true` closes from the current width until both fingers have stopped against something, or as far "
        "as it goes, and holds there; `width_mm` is then ignored. Returns the measured width and each finger's stop."
    ),
    "input_schema": _obj({"hand": _HAND, "width_mm": {"type": ["number", "null"]}, "close": {"type": "boolean"}}),
}

RECALL = {
    "name": "recall",
    "description": (
        "Look again at the camera images of an EARLIER decision of this episode (the conversation keeps only the "
        "recent ones). They are attached to the next observation, labelled with their decision and camera, at full "
        "resolution. `cameras` null = all cameras of that decision. Nothing moves; it counts as a decision."
    ),
    "input_schema": _obj({
        "decision": {"type": "integer", "description": "the decision number whose observation you want to see"},
        "cameras": {"type": ["array", "null"], "items": {"type": "string", "enum": CAMERAS}, "minItems": 1, "maxItems": 3,
                    "description": "which cameras, or null for all"},
    }),
}

POSTURE_SHEET = {
    "name": "posture_sheet",
    "description": (
        "Look at one posture's review sheet: the posture drawn on the hand model at several values, most open first "
        "(its widest, middle and narrowest values and its press value; a hook at closure 0, 0.6, 1.2 where its fingers' "
        "stage ends, and 1.5 where its thumb's ends), each from four sides (thumb side, palm, fingertips, little-finger side), with "
        "its reference point, extra reference points, contact points, axes and a test object of its size. The reference "
        "sheet at the start shows every posture small; this is one posture in detail. Attached to the next observation. "
        "Nothing moves; it counts as a decision."
    ),
    "input_schema": _obj({"posture": {"type": "string", "description": "a library posture name"}}),
}

NOTE = {
    "name": "note",
    "description": (
        "Replace your memo (at most 2000 characters). The latest memo is shown to you in full at every decision; "
        "use it for progress, what each hand holds, and what is still uncertain. Nothing moves."
    ),
    "input_schema": _obj({"text": {"type": "string"}}),
}

DONE = {
    "name": "done",
    "description": "Declare the task finished. Use only after you have looked and confirmed the result; a person judges success.",
    "input_schema": _obj({"claim": {"type": "string", "description": "what is now true and how you checked it"}}),
}

GIVE_UP = {
    "name": "give_up",
    "description": "Stop because the task cannot be done as asked. Use only after you have looked and checked; a person "
                   "judges whether it could have been done.",
    "input_schema": _obj({"reason": {"type": "string", "description": "why it cannot be done as asked, and what you checked"}}),
}

#: Tools that never move the robot. The loop validates every tool call locally.
NON_MOVING = {"locate", "scan_scene", "measure_object", "recall", "posture_sheet", "note", "done", "give_up"}
#: Claude compiles the strict schemas together. Keep the combined grammar small by sending these tools without
#: strict mode. The other motion tools, including close_hand, use strict mode.
CLAUDE_NON_STRICT = NON_MOVING | {"move_palm", "move_both"}

CONDITIONS = {
    "multifinger": [LOCATE, SCAN_SCENE, MEASURE_OBJECT, MOVE_PALM, MOVE_BOTH, SET_ARM_JOINTS, SET_HAND_SHAPE, CLOSE_HAND,
                    SET_HAND_JOINTS, MOVE_FINGERTIP, RECALL, POSTURE_SHEET, NOTE, DONE, GIVE_UP],
    "gripper": [LOCATE, SCAN_SCENE, MEASURE_OBJECT, MOVE_PALM, MOVE_BOTH, SET_ARM_JOINTS, GRIPPER, RECALL, NOTE, DONE, GIVE_UP],
}

#: At most this many tool calls in one decision, at most one of them moving the robot.
MAX_CALLS_PER_DECISION = 6


def toolset(condition: str) -> list[dict[str, Any]]:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown hand condition `{condition}` (have {', '.join(CONDITIONS)})")
    return CONDITIONS[condition]


def wire_schema(schema: dict[str, Any], min_values: int = 15) -> dict[str, Any]:
    """The input schema as sent to a provider (both providers alike): a long list of names (an enum of at least
    `min_values`) that occurs more than once in the tool is written once under `$defs` and referred to by `$ref`.
    For example, several hand specifications use the same list of point names.
    The local schema stays as it is: `validate` and the loop's filling read it, not this."""
    import copy
    import json as _json

    seen: dict[str, int] = {}

    def count(x):
        if isinstance(x, dict):
            e = x.get("enum")
            if isinstance(e, list) and len(e) >= min_values:
                k = _json.dumps(e)
                seen[k] = seen.get(k, 0) + 1
            for v in x.values():
                count(v)
        elif isinstance(x, list):
            for v in x:
                count(v)
    count(schema)
    shared = {k for k, n in seen.items() if n > 1}
    if not shared:
        return schema
    names: dict[str, str] = {}
    for k in sorted(shared, key=lambda k: -len(_json.loads(k))):
        e = _json.loads(k)
        base = ("hand_point" if set(e) == set(_ANY_POINT) else "reference" if "between" in e
                else "axis" if "palm_normal" in e else "names")
        name, i = base, 2
        while name in names.values():
            name, i = f"{base}_{i}", i + 1
        names[k] = name
    defs: dict[str, Any] = {}

    def swap(x):
        if isinstance(x, dict):
            e = x.get("enum")
            if isinstance(e, list) and _json.dumps(e) in names:
                n = names[_json.dumps(e)]
                defs[n] = {kk: vv for kk, vv in x.items() if kk not in ("description",)}
                return {"$ref": f"#/$defs/{n}", **({"description": x["description"]} if "description" in x else {})}
            return {kk: swap(vv) for kk, vv in x.items()}
        if isinstance(x, list):
            return [swap(v) for v in x]
        return x
    out = swap(copy.deepcopy(schema))
    out["$defs"] = defs
    return out


def validate(tool: dict[str, Any], args: Any) -> str:
    """Why `args` do not fit the tool's schema, or ''. A small checker for the
    shapes used here (objects, enums, numbers, nullable, fixed-size arrays)."""
    return _check(tool["input_schema"], args, tool["name"])


def _check(schema: dict[str, Any], value: Any, where: str) -> str:
    types = schema.get("type")
    types = types if isinstance(types, list) else [types]
    if value is None:
        return "" if "null" in types else f"{where}: null is not allowed"
    kind = {dict: "object", list: "array", str: "string", bool: "boolean"}.get(type(value))
    if kind is None and isinstance(value, (int, float)):
        kind = "number"
    if kind == "number" and not math.isfinite(value):
        return f"{where}: {value} is not a finite number"
    if kind == "number" and "integer" in types and "number" not in types and value != int(value):
        return f"{where}: expected an integer, got {value}"
    if kind not in types and not (kind == "number" and "integer" in types):
        return f"{where}: expected {'/'.join(t for t in types if t)}, got {kind}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{where}: {value!r} is not one of {schema['enum']}"
    if kind == "object":
        props = schema.get("properties", {})
        extra = set(value) - set(props)
        if extra and schema.get("additionalProperties") is False:
            return f"{where}: unknown field(s) {sorted(extra)}"
        for k in schema.get("required", []):
            if k not in value:
                return f"{where}: missing `{k}`"
        for k, sub in props.items():
            if k in value:
                err = _check(sub, value[k], f"{where}.{k}")
                if err:
                    return err
    if kind == "array":
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 10**9):
            return f"{where}: expected {schema.get('minItems')}..{schema.get('maxItems')} items, got {len(value)}"
        for i, item in enumerate(value):
            err = _check(schema.get("items", {}), item, f"{where}[{i}]")
            if err:
                return err
    if kind == "number" and not (value == value and abs(value) != float("inf")):
        return f"{where}: not a finite number"
    return ""
