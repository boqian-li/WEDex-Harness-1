"""Synthetic fixtures for offline station calibration."""
import numpy as np
import pytest

from we_robot.commissioning import camera, check_limits, plane, read
from we_robot.commissioning.fitting import glove_shift, project, solve
from we_robot.commissioning.surface import depth_scale, table
from we_robot import ROOT

TEMPLATES = ROOT / "configs/hardware-example"


def fixture():
    env = read(TEMPLATES, "envelope")
    env.update(box_min=[-.5, -.5, .85], box_max=[.5, .5, 1.2])
    view = dict(width=320, height=240, K=[[300, 0, 160], [0, 300, 120], [0, 0, 1]], distortion=[0.]*5,
                T_world_optical=[[1,0,0,0],[0,-1,0,0],[0,0,-1,1.8],[0,0,0,1]])
    return env, camera("ego_camera", view)


def test_board_and_table():
    env, cam = fixture()
    xy = np.array([[x, y] for x in (-.1, .1) for y in (-.1, .1)])
    data = {"boards": []}
    for x, y in [(.04,.02),(.3,0),(0,.3),(0,-.3),(.04,.02)]:
        uv = project(cam, np.column_stack((xy + [x, y], np.full(4, .81))))
        data["boards"].append(dict(xy_m=xy.tolist(), uv_px=uv.tolist(), thickness_m=.01))
    fitted, _ = table(data, env, cam)
    np.testing.assert_allclose(plane(fitted), [0., 0., .8], atol=1e-7)
    assert fitted["table_z"] == .8
    data = dict(table_points_m=[[0,0,.8],[.3,0,.803],[0,.3,.794],[0,-.3,.806],[0,0,.8]])
    raised, _ = table(data, fitted, cam)
    np.testing.assert_allclose(plane(raised), [.01, -.02, .8], atol=1e-7)
    assert raised["box_min"][2] == pytest.approx(.865)
    data["table_points_m"][-1][-1] += .008
    with pytest.raises(ValueError, match="centre"):
        table(data, env, cam)


def test_depth_and_limits():
    env, cam = fixture()
    env["table_z"] = .8
    d = dict(width=320, height=240, fps=30, K=cam.K.tolist(), model="pinhole", distortion=[0.]*5,
             depth_scale_m=.001, depth_to_color=dict(rotation=np.eye(3).flatten().tolist(),
                                                     translation=[0., 0., .02]))
    raw = np.full((240, 320), 1000, np.uint16)
    assert depth_scale([raw], d, cam, env)[0] == .98
    with pytest.raises(ValueError, match="samples"):
        depth_scale([raw*2], d, cam, env)
    backend = read(TEMPLATES, "backend")
    check_limits(env, backend)
    for bad in [dict(table_z=.9), dict(max_step_deg=4), dict(max_track_lag_m=-1),
                dict(table_plane=dict(z0=.8, slope_x=.09, slope_y=0))]:
        with pytest.raises(ValueError):
            check_limits(env | bad, backend)
    for bad in [dict(speed_m_s=10), dict(joint_speed_deg_s=0), dict(passive_hand_joints={"left":[20], "right":[]})]:
        with pytest.raises(ValueError):
            check_limits(env, backend | bad)


def test_glove_alignment():
    uv = np.array([(x, y) for x in range(65, 120) for y in range(30, 83)])
    img = np.full((150, 180, 3), 255, np.uint8)
    img[30-2-4:83+2-4, 65-2+8:120+2+8] = 0
    shift, iou = glove_shift(img, uv)
    assert tuple(shift) == (8, -4) and iou == pytest.approx(1)
    with pytest.raises(ValueError, match="glove"):
        glove_shift(img*0+255, uv)


def test_fit_and_held_out_checks():
    target = np.array([.2, -.3, 1., 2., 0., 0., 0., .001, .002, .003])
    matrix = np.random.default_rng(8).normal(size=(22, 10))
    matrix[:, 7:] *= 1000

    def data(p):
        r = matrix @ (p - target)
        return r[:16].reshape(-1, 2), r[16:20], r[20:]

    result = solve(data, 8, 4, 2)
    np.testing.assert_allclose(result["joint_zero_correction_deg"], target[:7], atol=1e-5)
    np.testing.assert_allclose(result["gravity_compliance_rad_per_Nm"], [0,.001,0,.002,0,.003,0], atol=1e-6)
    with pytest.raises(ValueError, match="Arm fit failed"):
        solve(lambda p: (*data(p)[:2], np.array([8., -7.])), 8, 4, 2)


def test_board_photo(tmp_path):
    import cv2
    from we_robot.commissioning.surface import board_point, grid_corners

    _, cam = fixture()
    img = np.full((240, 320), 255, np.uint8)
    pattern = np.indices((6, 8)).sum(0) % 2 * 255
    img[60:180, 80:240] = np.repeat(np.repeat(pattern, 20, axis=0), 20, axis=1)
    assert cv2.imwrite(str(tmp_path / "grid.png"), img)
    row = dict(inner_corners=[7, 5], square_m=.06, thickness_m=.01, image="grid.png")
    xyz = board_point(grid_corners(tmp_path, row, cam), cam)
    assert xyz[2] == pytest.approx(.89, abs=.002)


def test_fitted_frames_match_mujoco(tmp_path):
    """A mount correction moves the fingers exactly once. The nominal TCP stays on Link7."""
    import os
    import subprocess
    import sys

    from we_robot.kinematics import REFERENCE
    from we_robot.commissioning.fitting import write_model
    import json

    if not REFERENCE:
        pytest.skip("Needs installed assembly")
    shift = dict(left=[3., 0., 4.], right=[-2., 0., 1.])
    write_model({s: dict(adopted_link7_mm=xyz) for s, xyz in shift.items()}, tmp_path/"robot.urdf")
    correction = {s: dict(joint_offsets_deg=[.2]*7, joint_zero_correction_deg=[1.,2.,0.,1.,0.,0.,0.],
                          gravity_compliance_rad_per_Nm=[0,.0003,0,.0004,0,.0005,0]) for s in shift}
    (tmp_path/"correction.json").write_text(json.dumps(correction))

    # The URDF is selected once per process, before importing the geometry modules.
    script = """
import sys
import numpy as np
from we_robot.commissioning import SIDES, calibrated_geometry
from we_robot.kinematics import HandPoints, FLANGE_TO_TCP
kin, body = calibrated_geometry(sys.argv[1], dict(table_z=.8, table_plane=None))
arms = {s: np.linspace(-.3, .2, 7) for s in SIDES}
hands = {s: np.zeros(20) for s in SIDES}
body._set(arms, hands)
for s in SIDES:
    pose = kin.tcp(s, arms[s])
    link = body.d.body(kin.arm_link(s))
    rotation = link.xmat.reshape(3,3)
    np.testing.assert_allclose(pose.p, link.xpos + rotation @ FLANGE_TO_TCP, atol=1e-8)
    tips = HandPoints().points(s, pose, hands[s])
    np.testing.assert_allclose(tips["index_finger"], body.d.body(s[0]+"_index_finger_tip").xpos, atol=1e-8)
    mount = rotation.T @ (body.d.body(s[0]+"_base").xpos - link.xpos)
    delta = [3.,0.,4.] if s == "left" else [-2.,0.,1.]
    np.testing.assert_allclose(mount, np.array([0.,-.127,.007]) + np.array(delta)/1000, atol=1e-8)
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True,
                   env=dict(os.environ, WEDEX_URDF=str(tmp_path/"robot.urdf")))
