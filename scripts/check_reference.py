"""Verify the exact local assembly and compare all frozen finger endpoints against MuJoCo."""
import hashlib
import json
import os
from pathlib import Path

from .assets import ROOT, verify

KEYFRAME_SHA256 = "14ab840a547042161a55b01fde19bfbc6ea00c0c7b8f4c116a1638929873913e"


def frozen_table():
    poses = json.loads((ROOT / "we_robot/hands/wuji2_postures.json").read_text())["postures"]
    rows = {n: [pose[s] for s in ("left", "right")] for n, pose in poses.items()}
    if hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != KEYFRAME_SHA256:
        raise ValueError("The keyframe table differs from the reference")
    return poses


def check():
    if not os.environ.get("WEDEX_URDF"):
        raise SystemExit("Set WEDEX_URDF to your local copy of the reference assembly.")
    path = Path(os.environ["WEDEX_URDF"]).expanduser().resolve(strict=True)
    from .download_assets import LOCAL, verify_robot
    if path == (LOCAL / "robot.urdf").resolve():
        verify_robot(LOCAL)
    else:
        verify(path, collision=True)
    poses = frozen_table()

    import mujoco as mj
    import numpy as np
    from we_robot.kinematics import ArmFK, HandPoints, URDF

    if URDF != path or mj.__version__ != "3.17.0":
        raise SystemExit("Use the locked environment and set WEDEX_URDF before starting Python.")
    spec = mj.MjSpec.from_file(str(path))
    spec.compiler.fusestatic = False
    m = spec.compile()
    d = mj.MjData(m)
    fk = ArmFK()
    hands = HandPoints()
    max_error, count = 0., 0
    for side, hand in hands.hands.items():
        ids = [int(m.joint(name).qposadr[0]) for name in hand.names]
        tcp = fk.tcp(side, np.zeros(7))
        for pose in poses.values():
            for row in pose[side]:
                angles = np.radians(row["joints_deg"])
                d.qpos[ids] = angles
                mj.mj_kinematics(m, d)
                for finger, calculated in hands.points(side, tcp, angles).items():
                    measured = d.body(f"{side[0]}_{finger}_tip").xpos
                    error = float(np.linalg.norm(calculated - measured))
                    if not np.isfinite(error):
                        raise ValueError("Non-finite fingertip error")
                    max_error = max(error, max_error)
                    count += 1
    mounts = ("top_camera", "wrist_camera_left", "wrist_camera_right")
    for link in mounts:
        m.body(link)
    report = {"ok": count == 2620 and max_error < 1e-7, "fingertips_checked": count,
              "max_error_m": max_error, "joints": m.njnt, "camera_links": len(mounts)}
    if path == (LOCAL / "robot.urdf").resolve():
        from we_harness.backends.keys import Keyboard
        from we_harness.backends.reference import load_scene, scene
        config = load_scene()
        sim = scene(config, Keyboard(0, config["table_z_m"]))
        views = ("ego_camera", "wrist_left", "wrist_right")
        for name, link in zip(views, mounts, strict=True):
            if sim.cam_bodyid[sim.camera(name).id] != sim.body(link).id:
                raise ValueError(f"Wrong mount for {name}")
        report.update(agent_views=list(views), replay_views=sim.ncam - len(views))
    return report


if __name__ == "__main__":
    report = check()
    print(json.dumps(report))
    raise SystemExit(int(not report["ok"]))
