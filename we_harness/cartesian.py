"""Model-facing capabilities of the Cartesian adapter. Joint episodes keep the original v4 prompt."""
from .ablation import _apply


def adapt_prompt(template: str) -> str:
    """Edit the stock v4 template after ablations, before inserting station or task text."""
    if "HOW THE TOOLS BEHAVE" not in template:
        return template  # Custom templates describe their own tools.
    edits = [
        ("cut", "; a `dry_run` reports where any chosen reference is now"),
    ]
    if "with `posture`, `reference_at`" in template:
        edits.extend([
            ("cut", " A posture's reference point where the fingers stand now", "\n"),
            ("cut", "; or let `move_palm` change it on the way", ". `dry_run` shows the plan"),
        ])
    if "Every motion's report has a `clearance` section" in template:
        edits.extend([
            ("cut", " Every motion's report has a `clearance` section:", "\n"),
            ("cut", " The clearance report compares a motion", "\n"),
            ("cut", "- The clearance report includes something carried", "- The whole hand moves"),
            ("cut", " The clearance report covers all of them;", "\n"),
        ])
    edits.extend([
        ("swap", "`move_palm` / `move_both` solve the arm joints for a hand pose you give",
         "`move_palm` moves one hand at a time"),
        ("cut", ", `set_arm_joints` sets an arm's 7 joint angles", ", and `move_palm` with"),
        ("swap", "every arm's and hand's", "each hand's"),
        ("cut", "- `move_palm` moves the reference point along straight segments",
         "- `close_hand` closes" if "- `close_hand` closes" in template else "- Fingers stopping"),
        ("swap", "HOW THE TOOLS BEHAVE",
         "HOW THE TOOLS BEHAVE\n"
         "- `move_palm` moves one hand in steps from its measured pose. Each step can be refused. "
         "Read the reported position before planning the next motion.\n"
         "- Use `dry_run` only on finger tools that list it. Each `move_palm` call requests real motion."),
        ("cut", "- A refused motion names the part", "COMMAND AND MEASURED"),
        ("cut", "- It refuses only what would harm the robot:", "- Objects are yours to judge."),
        ("swap", "- A refused action did nothing; its report says which rule it broke. Change the action rather than repeating it.",
         "- A later step can be refused after earlier steps have moved the robot. Check the measured result."),
    ])
    return _apply(template, edits)


def adapt_tools(tools: list[dict], backend, step_m: float) -> None:
    """Restrict the episode's private schema copy. Reject unsupported inputs during validation."""
    for tool in tools:
        schema = tool["input_schema"]
        props = schema["properties"]
        remove = {"assume"}
        if tool["name"] == "close_hand" and not hasattr(backend, "step_hands"):
            tool["description"] = tool["description"].replace(
                "the two hands close together", "the left hand closes first, then the right")
            props["hand"]["description"] = "left, right or both (left first, then right)"
        if tool["name"] == "move_palm":
            remove.update({"via", "shape_on_the_way", "press_mm", "allow_arm_swing", "dry_run"})
            tool["description"] = (
                "Move one hand in steps. Choose a reference point on the hand and give an absolute target "
                "or a displacement from its measured position. Use approach for a two-leg move. "
                "Use rotate_deg or orient to turn about the reference point. Read stop and reference_end."
            )
            props["by"]["description"] = "Displacement from the measured reference point in metres, or null."
            if "to_point" in props:
                props["by"]["description"] += " With to_point, offset that point instead."
            props["rotate_deg"]["description"] = "Rotation vector in degrees about the reference point, or null."
            props["rotate_frame"]["description"] = "Base coordinates (default) or hand axes for rotate_deg."
            props["orient"]["description"] = "Align a hand axis to a direction, optionally with a second axis."
            if "reference_at" in props:
                props["reference_at"]["description"] = (
                    "Use the reference of the current posture at this parameter value without changing the fingers, or null."
                )
            limit = min(10., 1000 * min(backend.max_step_m, step_m))
            if getattr(backend, "supports_probe", False) and limit >= .5:
                props["until_blocked_mm"]["description"] = (
                    f"Probe in increments of 0.5 to {limit:g} mm. Use a straight translation without "
                    "approach or rotation. Stop when the hand stops following. Use null for a normal move."
                )
            else:
                remove.add("until_blocked_mm")
        for field in remove.intersection(props):
            del props[field]
            schema["required"].remove(field)
