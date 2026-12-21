"""Load a complete or partially overridden v2 preset before opening a backend."""
from dataclasses import asdict
import json
import math
from pathlib import Path

from . import HARNESS_ROOT


def check_play_mode(config, *, has_model, tool_tour):
    """The keyboard script and guided tour depend on the full set of tools."""
    if tool_tour and not has_model:
        raise ValueError("--tool-tour requires --model")
    if read_harness(config).get("ablation") and (not has_model or tool_tour):
        raise ValueError("Ablations require free play with --model.")


def read_harness(path):
    base = json.loads((HARNESS_ROOT / "configs/harness.v2.json").read_text())
    raw = json.loads(Path(path).read_text())
    for key in raw.keys() - base.keys() - {"ablation", "exclude_tools"}:
        raise ValueError(f"Unknown harness setting {key}")
    for key in ("budget", "context", "actions"):
        if not isinstance(raw.get(key, {}), dict):
            raise ValueError(f"Expected an object for {key}")
        raw[key] = {**base[key], **raw.get(key, {})}
    h = {**base, **raw}
    if h.get("ablation") == "no_postures":
        h["reference_sheet"] = None
    # Import after the CLI has selected the URDF.
    from .actions import ActionConfig
    from .loop import Budget
    from .context import ContextConfig
    for group, cls in (("budget", Budget), ("context", ContextConfig), ("actions", ActionConfig)):
        values = h[group]
        defaults = asdict(cls())
        if values.keys() != defaults.keys():
            raise ValueError(f"Check {group} settings: {sorted(values.keys() ^ defaults.keys())}")
        for key, val in values.items():
            if val is None and key in {"max_decisions", "max_api_trouble_minutes",
                                       "shape_tip_floor_m", "shape_camera_floor_m"}:
                continue
            sample = defaults[key]
            if key == "trajectory":
                ok = val in ("steps", "continuous")
            elif key == "stage_lifts_m":
                ok = isinstance(val, list) and len(val) > 0 and all(
                    type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in val)
            elif type(sample) is bool:
                ok = type(val) is bool
            elif type(sample) is int:
                ok = type(val) is int and val >= (0 if key == "max_restarts" else 1)
            else:
                ok = type(val) in (int, float) and math.isfinite(val)
                if key not in ("shape_tip_floor_m", "shape_camera_floor_m"):
                    ok = ok and val >= 0
                if key in {"max_minutes", "step_m", "step_deg", "close_step_mm", "shape_step_deg",
                           "direct_step_deg", "max_waypoint_deg", "thumb_stage_step", "aperture_unit"}:
                    ok = ok and val > 0
                if key.endswith(("_ratio", "_share")):
                    ok = ok and val <= 1
            if not ok:
                raise ValueError(f"Invalid {group}.{key}")
    return h
