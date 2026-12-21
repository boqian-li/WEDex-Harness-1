"""Check installation and calibration inputs without physical devices."""
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from examples.station import camera, load
from scripts.download_assets import LOCAL, LOCK, ROOT, verify
from we_harness.backends.reference import CONFIG, ReferenceRobot, load_scene
from we_robot.kinematics import REFERENCE, URDF


def test_assembly_sources():
    verify(ROOT / "robot", "robot")
    robot = ET.parse(ROOT / "robot/robot.urdf")
    assert len(robot.findall("link")) == 82
    assert len(robot.findall("joint")) == 81
    assert len(robot.findall("joint[@type='revolute']")) == 54
    for section in ("visual", "collision"):
        files = {m.get("filename") for m in robot.findall(f".//{section}/geometry/mesh")}
        assert len(files) == 77
        for name in files:
            group, relative = name.split("/", 1)
            if group == "mounts":
                assert name in LOCK["robot"]["files"]
            else:
                assert relative in LOCK[group]["files"]


def test_station_offline(tmp_path):
    base = ROOT / "configs/hardware-example"
    with pytest.raises(ValueError):
        load(base)
    data = {p.stem: json.loads(p.read_text()) for p in base.glob("*.json")}
    data["robot"]["rules"].update(note="Fixture only")
    data["envelope"].update(box_min=[0,0,.65], box_max=[1,1,1], table_z=.61,
                            min_hand_gap_m=.03,
                            tip_floor_m=0., housing_floor_m=.01, table_plane=dict(slope_x=.01,slope_y=0,z0=.61))
    k = [[300,0,320],[0,300,240],[0,0,1]]
    for name, view in data["cameras"].items():
        view.update(width=640, height=480, fps=30, K=k, distortion=[0.]*5)
        key = "T_world_optical" if name == "ego_camera" else "T_flange_optical"
        view[key] = np.eye(4).tolist()
        view[key][0][3] = .1
    data["ego_depth"].update(width=640, height=480, fps=30, K=k, depth_scale_m=.001,
                             depth_correction_scale=1., model="pinhole", distortion=[0.]*5,
                             depth_to_color=dict(rotation=np.eye(3).flatten().tolist(), translation=[0.]*3))
    for name, doc in data.items():
        (tmp_path / (name+".json")).write_text(json.dumps(doc))
    robot, env, views = load(tmp_path)
    assert env["table_z"] == .61 and "640x480" in robot["cameras"]["ego_camera"]
    flange = np.eye(4)
    flange[:2,:2] = [[0,-1],[1,0]]
    v = camera("wrist_left", views["wrist_left"], flange)
    np.testing.assert_allclose(v.T_world_optical[:3,3], [0,.1,0])
    with pytest.raises(ValueError):
        camera("wrist_left", views["wrist_left"])
    views["ego_camera"]["T_world_optical"][0][0] = -1
    (tmp_path / "cameras.json").write_text(json.dumps(views))
    with pytest.raises(ValueError, match="rotation"):
        load(tmp_path)


def test_bad_scene(tmp_path):
    cfg = load_scene()
    cfg["cameras"]["ego_camera"]["vertical_fov_deg"] = 0
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="ego_camera"):
        load_scene(path)


@pytest.mark.skipif(not REFERENCE or URDF != LOCAL / "robot.urdf", reason="Needs installed assembly")
def test_custom_table_and_camera(tmp_path):
    cfg = json.loads(CONFIG.read_text())
    cfg["table_z_m"] = .78
    cfg["cameras"]["ego_camera"].update(width=1280, height=960)
    cfg["cameras"]["wrist_left"].update(width=640, height=360, vertical_fov_deg=60)
    path = tmp_path / "raised.json"
    path.write_text(json.dumps(cfg))
    b = ReferenceRobot(scene_config=path)
    try:
        snap = b.snapshot()
        assert snap.table_z == b.table_at(.42, 0.) == b.envelope["table_z"] == .78
        assert b.m.geom("table").pos[2] + .025 == pytest.approx(.78)
        assert b.keys.top == pytest.approx(.834)
        from we_harness.keyboard_demo import read_score
        _, melody = read_score(next(image.jpeg for image in snap.images if image.camera == "ego_camera"))
        assert melody == [b.keys.names[i] for i in b.keys.score]
        wrist = snap.cameras["wrist_left"]
        assert (wrist.width, wrist.height) == (640,360)
        assert wrist.K[1,1] == pytest.approx(180 / np.tan(np.pi/6))
        assert "640x360" in b.embodiment["cameras"]["wrist_left"]
    finally:
        b.close()
