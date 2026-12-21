"""Offline calibration for recorded observations from a physical station."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import SIDES, VIEWS, array, calibrated_geometry, camera, load, read
from .surface import depth_scale, table


def save(out, name, data):
    with (out / (name + ".json")).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def run(stage, root, out, no_depth=False):
    m = read(root, "measurements")
    if stage == "surface":
        views = read(root, "cameras")
        head = camera("ego_camera", views["ego_camera"])
        env, report = table(m, read(root, "envelope"), head, root)
        if not no_depth:
            d = read(root, "ego_depth")
            frames = (np.load(root / f, allow_pickle=False) for f in m["depth_frames"])
            d["depth_correction_scale"], report["depth"] = depth_scale(frames, d, head, env)
        out.mkdir(parents=True, exist_ok=False)
        if not no_depth:
            save(out, "ego_depth", d)
        for key in ("robot", "backend"):
            save(out, key, read(root, key))
        save(out, "envelope", env)
        save(out, "cameras", views)
        save(out, "surface", report)
        load(out, depth=not no_depth)
        return

    if stage != "mount":
        os.environ["WEDEX_URDF"] = str(out / "robot.urdf")
    from ..body import BodyClearance
    from ..kinematics import REFERENCE
    from .fitting import fit_arm, fit_mount, overlay, write_model

    if not REFERENCE:
        raise ValueError("Point WEDEX_URDF at the original assembly for mount fitting")
    env, views = read(out, "envelope"), read(out, "cameras")
    if stage == "mount":
        body = BodyClearance()
        fits = {s: fit_mount(root, m[s]["wrist"], s, views["wrist_" + s], body) for s in SIDES}
        save(out, "mount", fits)
        write_model(fits, out / "robot.urdf")
    elif stage == "arms":
        body = BodyClearance()
        head = camera("ego_camera", views["ego_camera"])
        glove = array(m, "glove_mm", ()).item()
        if glove < 0:
            raise ValueError("Expected nonnegative glove thickness at contact")
        fits = {s: fit_arm(root, m[s], s, array(m["joint_offsets_deg"], s, (7,)),
                           glove, body, head, env) for s in SIDES}
        save(out, "correction", fits)
    else:
        kin, body = calibrated_geometry(out, env)
        if not m["overlays"]:
            raise ValueError("Provide a synchronized verification frame")
        for i, row in enumerate(m["overlays"]):
            dest = out / f"overlay-{i:03d}"
            dest.mkdir()
            overlay(body, kin, {name: views[name] for name in VIEWS}, row, root, dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("surface", "mount", "arms", "overlay"))
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--no-depth", action="store_true", help="Skip depth fitting in the surface stage")
    args = p.parse_args()
    os.umask(0o077)
    try:
        run(args.stage, args.input, args.output, args.no_depth)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        p.error(str(exc))
    print(f"{args.stage} complete. Review the local results before proceeding.")


if __name__ == "__main__":
    main()
