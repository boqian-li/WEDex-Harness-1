"""Registered ablations of the main harness.

Three ablations, each the main harness (harness.v2.json) with capabilities taken away, strictly:

  no_postures  the hand posture library and everything built on it: the tools `set_hand_shape`, `close_hand`,
               `posture_sheet`; the reference sheet image; the HAND POSTURES prompt section; the posture-bound
               references (`posture`, `approach`, `press`) and axes (`posture_axis` and every posture-named axis);
               `reference_at` and `shape_on_the_way`; the posture name, axes, opening and reference point in the
               state; the posture marks and the 1 cm bar on the wrist images. Kept: `set_hand_joints`,
               `move_fingertip`, the hand's joint facts, every posture-free reference point.
  no_depth     the head camera's depth and the perception built on it: `scan_scene`, `measure_object`,
               the automatic scan, the height map and every clearance report, measured objects and their ids,
               `assume`; `locate` from one ego_camera pixel (depth), and the depth fields of the other `locate`
               forms. Kept: `locate` from the same point marked in two or three cameras (triangulation) or with
               a known `plane`; the wrist-image marks (the robot's own points: body, not scene) without the 1 cm bar.
               Depth is still recorded in the evidence (never shown to the model).
  no_calibration  everything no_depth
               takes away, and also everything built on the cameras' calibration: `locate` (both forms: two-view
               triangulation and a pixel's ray onto a plane), the move targets that name a located point
               (`to_point`), the "Located points" state line, the wrist cameras' image directions in the state, the
               marks drawn on the wrist images (projected through the hand-eye calibration), the prompt's pixel
               convention and locate advice, and the cameras' model, resolution and mounting offsets in the embodiment
               facts. Kept: the three raw camera images and `recall`, which camera is which and roughly where it is
               (the head camera fixed above and behind, a wrist camera on each wrist looking along the fingers), the
               robot's own state (joints, hand poses and points from the arm's kinematics, the lowest parts), the table
               height, the workspace and every safety rule, the posture library and all motion and hand tools. Also
               kept, as a body part under a safety rule (its floor): each wrist camera's height over the table in the
               state and in refusals (one number, the housing's place; nothing that maps an image to the world).
               The calibration still runs underneath (safety checks, the recorded evidence); the model is never shown
               anything else derived from it.

Rules: a removed capability is ABSENT from the interface (tool list, schema, descriptions,
prompt), not offered and then refused; the ablation prompts are the main prompt with parts DELETED, nothing added
(no hint how to do without the capability); budget, safety checks and observations are otherwise the same.

Every text edit below is a deletion of an exact substring (`cut`), checked to occur exactly once, or, where a
deletion alone leaves a broken sentence, a minimal replacement (`swap`), listed so a reviewer sees each one.
`audit_*` scans what the model is shown for words of the removed capability.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

ABLATIONS = ("no_postures", "no_depth", "no_calibration")

#: the ablations without the head camera's depth (no_calibration includes all of no_depth)
NO_DEPTH = ("no_depth", "no_calibration")


def depth_off(ablation: str | None) -> bool:
    """True when the model is shown nothing of the head camera's depth (no_depth, and no_calibration on top of it)."""
    return ablation in NO_DEPTH


def calibration_off(ablation: str | None) -> bool:
    """True when the model is shown nothing derived from the cameras' calibration (no_calibration)."""
    return ablation == "no_calibration"


def target_words(ablation: str | None) -> str:
    """How a refusal names the target fields (no_calibration has no `to_point`)."""
    return "`to` or `by`" if calibration_off(ablation) else "`to`, `to_point` or `by`"


REMOVED_TOOLS = {
    "no_postures": {"set_hand_shape", "close_hand", "posture_sheet"},
    "no_depth": {"scan_scene", "measure_object"},
    "no_calibration": {"scan_scene", "measure_object", "locate"},
}

#: properties taken out of every tool schema that has them (any depth: move_both's left/right too)
REMOVED_FIELDS = {
    "no_postures": {"reference_at", "shape_on_the_way"},
    "no_depth": {"assume"},
    "no_calibration": {"assume", "to_point"},
}

#: what the executor gets for a removed field (its schema's "nothing")
NEUTRAL = {"reference_at": None, "shape_on_the_way": None, "assume": [], "to_point": None}

#: enum values taken out (references and hand axes that a posture defines)
POSTURE_REFERENCES = {"posture", "approach", "press"}
POSTURE_FREE_AXES = ["none", "palm_normal", "finger_direction", "thumb_side", "points", "hand_vector"]


def _cut(text: str, start: str, end: str | None = None) -> str:
    """Delete `start` (or from `start` up to, not including, `end`); each must occur exactly once."""
    i = text.find(start)
    if i < 0 or text.find(start, i + 1) >= 0:
        raise ValueError(f"ablation edit: {start[:60]!r} must occur exactly once")
    if end is None:
        return text[:i] + text[i + len(start):]
    if end == "$":                                   # up to the end of the text
        return text[:i]
    j = text.find(end, i + len(start))
    if j < 0:
        raise ValueError(f"ablation edit: {end[:60]!r} not found after {start[:40]!r}")
    return text[:i] + text[j:]


def _swap(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"ablation edit: {old[:60]!r} must occur exactly once")
    return text.replace(old, new)


# ── description edits, per ablation: {tool: {json path in the tool ('' = the tool description): [edit]}} ──
# an edit is ("cut", start[, end]) or ("swap", old, new); end "$" = to the end of the text
EDITS: dict[str, dict[str, dict[str, list[tuple]]]] = {
    "no_postures": {
        "move_palm": {
            "": [("cut", '"posture" (the usual choice) = ', '"tip_midpoint", "thumb_tip"'),
                 ("cut", ' (the reference sheet image shows them)'),
                 ("cut", '; with "posture", `reference_at` takes', '. The finger points move')],
            "properties/reference": [("cut", "posture = the current posture's own point", "tip_midpoint = ")],
            "properties/orient/properties/axis": [("cut", "posture_axis = ", "palm_normal = "),
                                                  ("cut", "; contact_finger_direction = ", "$")],
            "properties/assume": [("cut", " or posture")],
        },
        "measure_object": {
            "": [("cut", " and the angles between the object's axes and the posture axis")],
        },
        "set_hand_joints": {
            "": [("swap", "the same check as a posture change runs first", "a check runs first")],
        },
    },
    "no_depth": {
        "locate": {
            "": [("cut", ", or in ego_camera alone: the head camera has depth", ". Returns the triangulated"),
                 ("cut", " (they have no depth of their own)")],
            "properties/views": [("cut", ", or once in ego_camera (depth)")],
        },
        "move_palm": {
            "": [("cut", "Every motion report has a `clearance` section: ", "`dry_run` returns"),
                 ("cut", " and that report")],
            "properties/orient/properties/to": [("cut", "an object's axis from measure_object or ")],
        },
        "move_both": {
            "": [("cut", "; the `clearance` report covers both hands and anything you `assume`"),
                 ("cut", " and the report")],
        },
        "close_hand": {
            "": [("cut", " No clearance report: the closing stops where the fingers meet something.")],
        },
        "set_arm_joints": {
            "": [("swap", "Returns the joints reached and the clearance report.", "Returns the joints reached."),
                 ("swap", "the target hand pose, the check and the clearance report only",
                  "the target hand pose and the check only")],
        },
    },
}


def _merged(*parts: dict) -> dict:
    """Description edits of several ablations, applied one after the other (per tool and path, in order)."""
    out: dict[str, dict[str, list[tuple]]] = {}
    for part in parts:
        for tool, paths in part.items():
            for path, edits in paths.items():
                out.setdefault(tool, {}).setdefault(path, []).extend(edits)
    return out


#: no_calibration = no_depth's edits, then the targets that name a located point (`locate` itself is gone)
EDITS["no_calibration"] = _merged(EDITS["no_depth"], {
    "move_palm": {
        "": [("cut", ", `to_point` (a located point; `by` then offsets it)")],
        "properties/by": [("cut", ", or, with `to_point`, from that point (an offset)")],
    },
    "move_both": {
        "": [("cut", " / `to_point`")],
    },
})


#: the system prompt template (prompts/system.v4.md) under each ablation: deletions of the main template, so the
#: ablation prompts follow every later change of it; a `swap` is a minimal rewording where a deletion alone breaks
#: a sentence (listed for review in the report `prompt_diff`).
PROMPT_EDITS: dict[str, list[tuple]] = {
    "no_postures": [
        ("cut", "- Every posture has a reference point:", "- `reference` can be any point of the hand:"),
        ("cut", "`posture`, `approach`, `press`, "),
        ("cut", " (`press`: the `point` posture's pressing point on the index fingertip, between its pad and its very end)"),
        ("cut", "  - with `posture`, `reference_at`", "  The finger points move with the fingers"),
        ("swap", "(choose another point of the hand with `reference`)", "(choose the point of the hand with `reference`)"),
        ("cut", "- `set_hand_shape` changes the posture", "- The postures and the motion tools"),
        ("cut", "postures and the "),
        ("cut", "the postures cover common grasps, not every task, and "),
        ("cut", ", and the posture's own axes as the state names them", "\n- The first three"),
        ("swap", "finger direction (where the straight fingers point)\n", "finger direction (where the straight fingers point).\n"),
        ("swap", "The first three (thumb side", "The three (thumb side"),
        ("cut", " On each wrist image the harness marks that hand's own points:", "\n- The wrist cameras move"),
        ("cut", "the posture's axis, "),
        ("cut", "`close_hand` closes the posture until", "Fingers stopping does not show"),
        ("cut", " For the hooks, `target` applies to the hooking fingers", "\n"),
        ("cut", ", the posture", " or the hand, rather than nudging"),
        ("cut", ", and for a contact posture its opening (between the contact surfaces on the hand model) both ways"),
        ("cut", "; `close_hand` starts from the tighter", ". With `stop_at_contact` true"),
        ("cut", "HAND POSTURES\n{postures_text}\n\n"),
    ],
    "no_depth": [
        ("cut", "Before your first decision the harness scans the scene once", "`locate` gives one point:"),
        ("cut", "mark it once in ego_camera (the head camera has depth), or "),
        ("cut", " Every motion's report has a `clearance` section:", "\n- The wrist, the wrist cameras"),
        ("cut", ", with a 1 cm bar at the reference point's distance"),
        ("cut", "- Everything measured is from its latest measurement", "- Choose each action"),
        ("cut", ", the clearance report", ") without moving"),
        ("cut", "an object's axis from `measure_object`, or "),
        ("cut", "- The clearance report includes something carried", "- The whole hand moves"),
        ("swap", "The clearance report covers all of them; the state gives what is closest to each hand now, its lowest "
                 "fingertip", "The state gives each hand's lowest fingertip"),
        ("cut", "`locate` in ego_camera alone reads the depth under the pixel", "With two cameras it needs the SAME physical point"),
        ("swap", "With two cameras it needs the SAME physical point", "`locate` with two cameras needs the SAME physical point"),
        ("cut", "- `measure_object` also works in a wrist camera", "- A refused motion"),
    ],
}


#: no_calibration = no_depth's deletions, then everything that rests on the cameras' calibration: the pixel
#: convention, `locate` and its advice, the wrist-image marks, and targets at a located point
PROMPT_EDITS["no_calibration"] = PROMPT_EDITS["no_depth"] + [
    ("cut", " Images: pixel x to the right, y down, origin top-left, in the image as shown."),
    ("cut", "`locate` gives one point:", "\nTHE ROBOT (measured facts)"),
    ("cut", " On each wrist image the harness marks that hand's own points:", "\n- The wrist cameras move"),
    ("swap", "absolute (`to`), a located point (`to_point`, plus an offset `by`) or relative (`by`)",
     "absolute (`to`) or relative (`by`)"),
    ("swap", "(absolute, a located point plus an offset, or relative)", "(absolute or relative)"),
    ("cut", "`locate` with two cameras needs the SAME physical point",
     "The wrist cameras see the hand's surroundings close up."),
]

#: no_calibration: the embodiment facts without what rests on the calibration (deletions inside a fact; a fact that
#: is about located points only goes): each camera's model, resolution and mounting offset, and the measured
#: located-point-to-fingertip chain (its last clause on arm tracking stays)
_CAMERA_SPEC = re.compile(r"^.*?\b\d{3,4}x\d{3,4}\b,?\s*")       # "RealSense D455 colour, 640x480, " / "UVC 1280x720 "
_CAMERA_OFFSET = re.compile(r", about [\d.]+ cm beside the TCP")
_LOCATED_CHAIN = re.compile(r"from a located point to a fingertip moved there, .*?\)[.;] ", re.I)


def embodiment_for(embodiment: dict[str, Any], ablation: str | None) -> dict[str, Any]:
    """Remove measurements that depend on the omitted sensors from the model's view."""
    if not depth_off(ablation):
        return embodiment
    e = copy.deepcopy(embodiment)
    # Older hardware profiles combined depth-based localization and arm tracking in one entry.
    measured = [_LOCATED_CHAIN.sub("", m) for m in e["hands"]["measured"]]
    e["hands"]["measured"] = measured
    if not calibration_off(ablation):
        return e
    e["hands"]["measured"] = [m for m in measured if not BANNED["no_calibration"].search(m)]
    cams = {}
    for k, v in e["cameras"].items():
        if k in ("ego_camera", "wrist_left", "wrist_right"):
            v = _CAMERA_OFFSET.sub("", _CAMERA_SPEC.sub("", v))
        cams[k] = v
    e["cameras"] = cams
    return e


def prompt_template(template: str, ablation: str | None) -> str:
    """The system prompt template under an ablation (the main template unchanged without one)."""
    if not ablation:
        return template
    return _apply(template, PROMPT_EDITS[ablation])


def _apply(text: str, edits: list[tuple]) -> str:
    for e in edits:
        text = _cut(text, *e[1:]) if e[0] == "cut" else _swap(text, e[1], e[2])
    return text


def _node(tool: dict, path: str) -> dict:
    """The schema node a description path names ('' = the tool itself; 'properties/x/properties/y' inside the
    input schema)."""
    if not path:
        return tool
    node = tool["input_schema"]
    for part in path.split("/"):
        node = node[part]
    return node


def _strip(schema: Any, fields: set[str], ablation: str | None) -> Any:
    """Remove `fields` from every object schema (properties and required), and the posture enum values."""
    if isinstance(schema, list):
        return [_strip(x, fields, ablation) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: _strip(v, fields, ablation) for k, v in schema.items()}
    if isinstance(out.get("properties"), dict):
        out["properties"] = {k: v for k, v in out["properties"].items() if k not in fields}
        if isinstance(out.get("required"), list):
            out["required"] = [k for k in out["required"] if k not in fields]
    if ablation == "no_postures" and isinstance(out.get("enum"), list):
        e = out["enum"]
        if "between" in e and "tip_midpoint" in e:                 # a reference point list
            out["enum"] = [v for v in e if v not in POSTURE_REFERENCES]
        elif "palm_normal" in e and "hand_vector" in e:            # a hand axis list
            out["enum"] = [v for v in e if v in POSTURE_FREE_AXES]
    return out


def omit_inline_shape_prompt(text: str) -> str:
    start = "; or let `move_palm` change it on the way"
    return _cut(text, start, ". `dry_run` shows the plan") if start in text else text


def omit_inline_shape(tools: list[dict]) -> None:
    """Remove in-motion posture changes from an episode's private schemas and descriptions."""
    for tool in tools:
        if tool["name"] not in ("move_palm", "move_both"):
            continue
        schema = tool["input_schema"] = _strip(tool["input_schema"], {"shape_on_the_way"}, None)
        props = schema["properties"]
        if tool["name"] == "move_palm":
            tool["description"] = tool["description"].replace(
                " `shape_on_the_way` changes the posture while the arm moves.", "")
            if "reference_at" in props:
                node = props["reference_at"]
                node["description"] = node["description"].replace(" With shape_on_the_way: a value of the new posture.", "")
        else:
            tool["description"] = tool["description"].replace(" and shape_on_the_way", "")
            props["left"]["description"] = props["left"]["description"].replace("shape_on_the_way", "approach")


def tools_for(tools: list[dict[str, Any]], ablation: str | None) -> list[dict[str, Any]]:
    """The tool list a model is given under an ablation (copies; the main tools are never changed)."""
    if not ablation:
        return tools
    if ablation not in ABLATIONS:
        raise ValueError(f"unknown ablation `{ablation}` (have {', '.join(ABLATIONS)})")
    out = []
    for t in tools:
        if t["name"] in REMOVED_TOOLS[ablation]:
            continue
        t = copy.deepcopy(t)
        t["input_schema"] = _strip(t["input_schema"], REMOVED_FIELDS[ablation], ablation)
        for path, edits in EDITS[ablation].get(t["name"], {}).items():
            node = _node(t, path)
            node["description"] = _apply(node["description"], edits)
        out.append(t)
    if ablation == "no_postures":
        omit_inline_shape(out)
    return out


def fill_removed(name: str, args: dict[str, Any], ablation: str | None) -> dict[str, Any]:
    """The arguments as the executor expects them: each removed field given its neutral value (move_both's
    per-hand specs too). The model never sees or sends these fields."""
    if not ablation or not isinstance(args, dict):
        return args
    a = dict(args)
    for f in REMOVED_FIELDS[ablation]:
        a.setdefault(f, NEUTRAL[f])
    if name == "move_both":
        for side in ("left", "right"):
            if isinstance(a.get(side), dict):
                a[side] = {**{f: NEUTRAL[f] for f in REMOVED_FIELDS[ablation] if f != "assume"}, **a[side]}
    return a


# ── leak audit: words of the removed capability in anything the model is shown ──

#: phrases that use "posture" for the ARM (its joint configuration), not the hand posture library
_ARM_POSTURE = re.compile(r"(working posture|changes its posture|change its posture|arm's posture|arm posture|"
                          r"posture of the arm|its posture \(joints|the arm takes another posture)", re.I)

#: a name the MODEL chose for a located point or circle, echoed in a report ("stored as `rim`"): its own word, not
#: the library's. A model can choose a name that also names a posture.
_OWN_NAME = re.compile(r"stored as `[^`\n]{1,40}`")

BANNED = {
    "no_postures": re.compile(
        r"\bpostures?\b|set_hand_shape|close_hand|posture_sheet|shape_on_the_way|reference_at\b|reference_by_value|"
        r"reference sheet|posture_axis|contact_finger_direction|contact_face_normal|grasp[_ ]axis|"
        # Check named axes as well as posture names.
        r"object[_ ]axis|support[_ ]normal|pinch[_ ]axis|rim[_ ]axis|bar[_ ]axis|finger[_ ]row|"
        r"\b(tripod|tripod_tip|quadpod|quadpod_tip|palmar|pinch_side|pinch_pad_tip|pinch_pad|hook_index|"
        r"hook_index_middle)\b|`(open|flat|lateral|power|sphere|rim|hook)`", re.I),
    "no_depth": re.compile(
        r"depth|scan_scene|measure_object|measured objects?|\bassume|height ?map|clearance|"
        r"#\d+\b|object id|1 cm at the ref", re.I),
}
#: no_calibration: everything no_depth bans, and every word of locating through the cameras' calibration
BANNED["no_calibration"] = re.compile(
    BANNED["no_depth"].pattern + "|"
    r"\blocat(e|ed|es|ing)\b|pixel|triangulat|reprojection|view ray|calibrat|to_point|`plane`|"
    # (the image size the harness labels every image with is the image's own, not a calibrated number)
    r"RealSense|D455|\bUVC\b|beside the TCP|image (right|up)\b|image directions|marked in the images|"
    r"red ring|yellow (dots?|line)|the harness marks", re.I)


#: "clearance" for the robot's own parts (finger route, fingers against each other): not the scene's
_ROBOT_CLEARANCE = re.compile(r"(lowest fingertip, clearances|finger_clearance|finger route's clearance|"
                              r"clearance_m\b)", re.I)


#: the model's own memo, which every observation shows back verbatim as its last line ("MEMO: ...", context.py):
#: its own words, including any notes it wrote.
_OWN_MEMO = re.compile(r"(^|\n)MEMO: .*\Z", re.S)
#: and the log's echo of its own `note` call after a segment rotation: `note({"text": "..."})` (the same preflight)
_OWN_NOTE = re.compile(r'note\(\{"text": "(?:[^"\\]|\\.)*"\}\)')


def audit_text(text: str, ablation: str) -> list[str]:
    """Each banned word in `text` with a little context."""
    text = _OWN_NOTE.sub("note(<the model's own note>)", _OWN_MEMO.sub(r"\1MEMO: <the model's own memo>", text))
    if ablation == "no_postures":
        text = _OWN_NAME.sub("stored as <name>", _ARM_POSTURE.sub("<arm>", text))
    if depth_off(ablation):
        text = _ROBOT_CLEARANCE.sub("<robot>", text)
    hits = []
    for m in BANNED[ablation].finditer(text):
        hits.append(text[max(0, m.start() - 50): m.end() + 30].replace("\n", " "))
    return hits


#: content the MODEL wrote (its replies, reasoning summaries, tool calls) as each provider's request replays it: not
#: what the harness shows it, so exclude it from the audit.
_MODEL_ROLES = {"assistant", "model"}
_MODEL_ITEM_TYPES = {"reasoning", "function_call", "thinking", "redacted_thinking", "tool_use"}


def _texts(x: Any) -> list[str]:
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        role, kind = x.get("role"), x.get("type")
        if (isinstance(role, str) and role in _MODEL_ROLES) or (isinstance(kind, str) and kind in _MODEL_ITEM_TYPES):
            return []
        return [t for k, v in x.items() if k not in ("jpeg", "data", "image_url", "encrypted_content", "signature",
                                                     "thoughtSignature", "inline_data", "inlineData", "source")
                for t in _texts(v)]
    if isinstance(x, list):
        return [t for v in x for t in _texts(v)]
    return []


def audit_run(run_dir: Path, ablation: str) -> dict[str, list[str]]:
    """Scan a run's model-facing evidence: the system prompt, the tool list and every request sent to the model
    (state texts, tool reports, log, memo). {file: [hits]} for the files with hits."""
    run_dir = Path(run_dir)
    out: dict[str, list[str]] = {}
    files = [run_dir / "system_prompt.txt", run_dir / "tools.json", *sorted((run_dir / "model").glob("*_request.json"))]
    for f in files:
        if not f.is_file():
            continue
        raw = f.read_text()
        try:
            texts = _texts(json.loads(raw)) if f.suffix == ".json" else [raw]
        except json.JSONDecodeError:
            texts = [raw]
        hits = [h for t in texts for h in audit_text(t, ablation)]
        if hits:
            out[str(f.relative_to(run_dir))] = hits
    return out
