"""Validate joint planning parameters shared by simulation and hardware templates."""
import math


def validate_planning(cfg):
    def finite(x):
        return type(x) in (int, float) and math.isfinite(x)

    for key in ("ik_rest_gain", "ik_null_gain", "max_path_seg_deg"):
        if not finite(cfg[key]) or cfg[key] < 0 or (key == "max_path_seg_deg" and not cfg[key]):
            raise ValueError(f"Invalid planning parameter {key}")
    for row in (cfg["rest_weights"], cfg["rest_deg"]["left"], cfg["rest_deg"]["right"]):
        if not isinstance(row, list) or len(row) != 7 or not all(map(finite, row)):
            raise ValueError("Expected seven finite values per planning vector")
    if min(cfg["rest_weights"]) < 0:
        raise ValueError("Rest weights cannot be negative")
