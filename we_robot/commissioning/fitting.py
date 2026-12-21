"""Offline hand and arm fitting for the reference robot."""
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import SIDES, array, camera, plane
from ..body import GravitySag, _FastArm, is_hand_part
from ..hand_mount_fit import Shot, fit_hand, hand_points_link7
from ..kinematics import ArmFK, FLANGE_TO_TCP, HandPoints, MOUNT_BASES, URDF


def image(root, row, view):
    path = root / row["image"]
    img = cv2.imread(str(path))
    if img is None or img.shape[:2] != (view["height"], view["width"]):
        raise ValueError("Missing image or resolution mismatch")
    return img


def fit_mount(root, rows, side, view, body):
    cam = camera("wrist_" + side, view, np.eye(4))
    shots, shapes = [], set()
    if len({r["image"] for r in rows}) != len(rows):
        raise ValueError("Use different images for each hand shape")
    for i, row in enumerate(rows):
        q = np.radians(array(row, "hand_deg", (20,)))
        shot = Shot(image(root, row, view), q, side, cam.T_world_optical, cam.K, cam.distortion, body, str(i))
        if shot.glove_px < 50 or shot.glove_px > .9 * shot.w * shot.h or shot.cost(np.zeros(3))[0] >= 1000:
            raise ValueError(f"Check the glove in {side} wrist image {i}")
        shots.append(shot)
        shapes.add(tuple(q))
    if len(shapes) < 3:
        raise ValueError("Use at least three distinct wrist poses per hand")
    result = fit_hand(shots, refine=True)
    if min(result["whole_glove_iou"]) < .2:
        raise ValueError("Check wrist glove segmentation")
    if not result["enough_inliers"] or len({tuple(rows[int(i)]["hand_deg"]) for i in result["inliers"]}) < 3:
        raise ValueError(f"Need three consistent hand shapes on the {side}")
    return result


def write_model(fits, output):
    """Bake Link7-frame translations into a private copy. Leave the source assembly intact."""
    tree = ET.parse(URDF)
    for side in SIDES:
        mounts = [j for j in tree.findall("joint") if j.find("child").get("link") == MOUNT_BASES[side]]
        if len(mounts) != 1 or mounts[0].get("type") != "fixed" or mounts[0].find("parent").get("link") != ArmFK.arm_link(side):
            raise ValueError("Expected one fixed Link7 hand mount")
        origin = mounts[0].find("origin")
        p = np.array(origin.get("xyz").split(), float) + array(fits[side], "adopted_link7_mm", (3,)) / 1000
        origin.set("xyz", " ".join(map(str, p)))
    for mesh in tree.iter("mesh"):
        mesh.set("filename", str((URDF.parent / mesh.get("filename")).resolve(strict=True)))
    with output.open("xb") as f:
        tree.write(f, encoding="utf-8", xml_declaration=True)


def project(cam, world):
    t = cam.T_world_optical
    xyz = (world - t[:3, 3]) @ t[:3, :3]
    if not len(xyz) or np.any(xyz[:, 2] <= .02):
        raise ValueError("Geometry behind the camera")
    return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), cam.K, cam.distortion)[0].reshape(-1, 2)


def glove_shift(img, uv):
    """Align the model silhouette with a nearby dark glove by intersection over union."""
    h, w = img.shape[:2]
    if np.any(uv < 0) or np.any(uv >= [w, h]):
        raise ValueError("Use a head image with the whole hand visible")
    mask = np.zeros((h, w), np.uint8)
    x, y = uv.astype(int).T
    mask[y, x] = 1
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    dark = (img.max(axis=2) < 60).astype(np.uint8)
    near = cv2.dilate(mask, np.ones((81, 81), np.uint8))
    _, labels = cv2.connectedComponents(dark * near)
    overlaps = np.bincount(labels[mask > 0])
    if len(overlaps) < 2:
        raise ValueError("No overlapping black glove")
    g = (labels == 1 + np.argmax(overlaps[1:])).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    m = mask[y:y+h, x:x+w]
    padded = np.pad(g, 30)
    inter = np.rint(cv2.matchTemplate(padded[y:y+h+60, x:x+w+60], m, cv2.TM_CCORR))
    iou = inter / np.maximum(1, m.sum() + g.sum() - inter)
    v, u = np.unravel_index(iou.argmax(), iou.shape)
    if iou[v, u] < .2 or max(abs(u-30), abs(v-30)) == 30:
        raise ValueError("Check glove contrast and initial alignment")
    return np.array([u-30, v-30]), float(iou[v, u])


def flange(fk, q):
    p, r, *_ = fk.frames(q)
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, p - r @ FLANGE_TO_TCP
    return t


def solve(residuals, n, n_fit, n_val):
    """Fit J1–4, then allow J5 if needed. Compliance is limited to J2, J4 and J6."""
    if n < 6 or n_fit < 4 or n_val < 2:
        raise ValueError("Need at least six poses, four fit touches and two independent checks")
    stages = []
    start = np.zeros(10)
    before, _, _ = residuals(start)
    for free in (4, 5):
        def unpack(x):
            return np.r_[x[:free], np.zeros(7-free), x[free:]]

        def loss(x):
            pixel, touch, _ = residuals(unpack(x))
            return np.r_[pixel.ravel(), touch * 3]

        result = least_squares(loss, np.zeros(free+3), loss="soft_l1", f_scale=3., max_nfev=300,
                               bounds=(np.r_[np.full(free, -6.), np.zeros(3)],
                                       np.r_[np.full(free, 6.), np.full(3, .01)]))
        p = unpack(result.x)
        pixel, fit, check = residuals(p)
        diagnostic = dict(free_joints=free, before_px=np.linalg.norm(before, axis=1).tolist(),
                          after_px=np.linalg.norm(pixel, axis=1).tolist(),
                          fit_mm=fit.tolist(), validation_mm=check.tolist())
        stages.append(diagnostic)
        if (result.success and np.linalg.matrix_rank(result.jac) == free + 3
                and np.max(p[7:]) < .00999 and np.max(np.abs(p[:7])) < 5.95 and max(diagnostic["after_px"]) <= 20
                and np.max(np.abs(fit)) <= 4 and np.max(np.abs(check)) <= 4):
            c = np.zeros(7)
            c[[1, 3, 5]] = p[7:]
            return dict(joint_zero_correction_deg=p[:7].tolist(),
                        gravity_compliance_rad_per_Nm=c.tolist(), stages=stages)
    raise ValueError(f"Arm fit failed. Check pose diversity, image alignment and touch residuals: {stages}")


def fit_arm(root, rows, side, offsets, glove_mm, body, cam, env):
    fk = _FastArm(ArmFK(), side)
    sag = GravitySag({}, model=body)
    base = np.radians(offsets)
    sx, sy, z0 = plane(env)
    hand = HandPoints()
    samples = []
    scores = []
    if len({r["image"] for r in rows["poses"]}) != len(rows["poses"]):
        raise ValueError("Use different images for each arm pose")
    for row in rows["poses"]:
        q = np.radians(array(row, "arm_deg", (7,))) + base
        parts, _ = hand_points_link7(body, side, np.radians(array(row, "hand_deg", (20,))))
        pts = np.vstack([p[::6] for p in parts.values()])
        t = flange(fk, q)
        uv = project(cam, pts @ t[:3, :3].T + t[:3, 3])
        shift, iou = glove_shift(image(root, row, dict(width=cam.width, height=cam.height)), uv)
        scores.append(iou)
        samples.append((q, pts, uv.mean(0) + shift))
    if len({tuple(q) for q, _, _ in samples}) < 6:
        raise ValueError("Use distinct in-air poses")
    touches = []
    for row in rows["touches"] + rows["validation"]:
        q = np.radians(array(row, "arm_deg", (7,))) + base
        h = np.radians(array(row, "hand_deg", (20,)))
        tip = hand.hands[side].tips(h)["index_finger"]
        touches.append((q, (hand.mounts[side] @ np.r_[tip, 1])[:3]))
    if len({tuple(q) for q, _ in touches}) != len(touches):
        raise ValueError("Repeated touch poses")
    n_fit = len(rows["touches"])

    def residuals(p):
        def pose(q):
            ang = q + np.radians(p[:7])
            torque = sag.torques(side, ang)
            ang[[1, 3, 5]] += torque[[1, 3, 5]] * p[7:]
            return flange(fk, ang)

        px, mm = [], []
        for q, pts, target in samples:
            t = pose(q)
            px.append(project(cam, pts @ t[:3, :3].T + t[:3, 3]).mean(0) - target)
        for q, tip in touches:
            t = pose(q)
            x, y, z = t[:3, :3] @ tip + t[:3, 3]
            mm.append((z - (z0 + sx*x + sy*y)) * 1000 - glove_mm)
        return np.array(px), np.array(mm[:n_fit]), np.array(mm[n_fit:])

    fit = solve(residuals, len(samples), n_fit, len(rows["validation"]))
    fit.update(joint_offsets_deg=offsets.tolist(), glove_iou=scores)
    return fit


def overlay(body, kin, views, row, root, destination):
    arms = {s: np.radians(array(row[s], "arm_deg", (7,))) for s in SIDES}
    hands = {s: np.radians(array(row[s], "hand_deg", (20,))) for s in SIDES}
    body._set(arms, hands)
    for name, view in views.items():
        t = None if name == "ego_camera" else flange(_FastArm(kin, name[6:]), arms[name[6:]])
        cam = camera(name, view, t)
        img = image(root, {"image": row[name]}, view)
        marks = img.copy()
        count = 0
        for part, item in body.bodies.items():
            if not item["side"] or (name != "ego_camera" and (not is_hand_part(part) or item["side"] != name[6:])):
                continue
            points = body._world(part)
            points = points[(points - cam.T_world_optical[:3, 3]) @ cam.T_world_optical[:3, 2] > .02]
            if not len(points):
                continue
            uv = project(cam, points)
            valid = (uv >= 0).all(1) & (uv < [cam.width, cam.height]).all(1)
            x, y = uv[valid].astype(int).T
            marks[y, x] = (60, 190, 255) if item["side"] == "left" else (240, 195, 50)
            count += len(x)
        if not count:
            raise ValueError(f"No visible geometry in {name}")
        dest = destination / (name + ".png")
        if not cv2.imwrite(str(dest), cv2.addWeighted(img, .42, marks, .58, 0)):
            raise OSError("Could not write overlay")
