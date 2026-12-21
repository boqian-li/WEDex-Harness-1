"""Wrist-camera marks help localize the hand when it occludes the head camera's view.

On each wrist image, for that camera's own hand: the current posture's reference point (a ring), for a posture with
contact points (the pinches, lateral, tripod, quadpod, palmar, disk) each contact point and, for the
contact postures, the line from the thumb's point to the opposing points' centre (the grasp axis), and a 1 cm scale bar at the reference point's
distance from the camera. Positions come from the hand's kinematics and the hand-eye calibration, so they are off
by a few millimetres (stated in the prompt). Facts only: where the hand's own points are in the image.
The raw images are kept in the evidence next to the marked ones.
"""

from __future__ import annotations

import numpy as np

from we_harness import geometry as g
from we_harness.types import Image

CAMERA_OF = {"left": "wrist_left", "right": "wrist_right"}


def _project(cam, pts: np.ndarray):
    import cv2

    T = np.linalg.inv(np.asarray(cam.T_world_optical, float))
    pc = np.atleast_2d(pts) @ T[:3, :3].T + T[:3, 3]
    if np.any(pc[:, 2] < 0.02):
        return None, pc
    uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), np.asarray(cam.K, float),
                              np.asarray(cam.distortion, float))
    return uv.reshape(-1, 2), pc


def mark_wrist_images(snap, executor) -> list[Image]:
    """The snapshot's images with the wrist ones marked (others unchanged). Ablations:
    no_postures draws nothing (the marks are posture points) and no 1 cm bar; no_depth keeps the marks (the hand's
    own points) without the 1 cm scale. The no_calibration variant omits all marks because projection needs
    hand-eye calibration."""
    import cv2

    ablation = getattr(executor, "ablation", None)
    if ablation in ("no_postures", "no_calibration"):     # no_calibration: the marks are projected through the calibration
        return list(snap.images)
    out = []
    for img in snap.images:
        side = next((s for s, c in CAMERA_OF.items() if c == img.camera), None)
        cam = (snap.cameras or {}).get(img.camera)
        if side is None or cam is None:
            out.append(img)
            continue
        try:
            im = cv2.imdecode(np.frombuffer(img.jpeg, np.uint8), cv2.IMREAD_COLOR)
            ref_h, _ = executor.reference_hand(side, "posture", snap)
            ref = g.to_base(snap, side, ref_h)
            uv, pc = _project(cam, ref)
            if uv is None:
                out.append(img)
                continue
            th = max(2, im.shape[1] // 400)
            post, _ = executor.posture_now(side, snap)
            if post is not None and executor.library.get(post[0]).contacts:
                # every posture with contact points (the pinches, lateral, tripod, quadpod, palmar; disk's
                # pads), at the posture's commanded value; the grasp line from the thumb's point to the opposing
                # points' centre for contact postures
                c = executor.contacts_on(side, post[0], executor.library.joints_deg(side, post[0], post[1]))
                names = list(c["points"])
                pts = np.array([g.to_base(snap, side, np.asarray(c["points"][f], float)) for f in names]
                               + [g.to_base(snap, side, np.asarray(c["opposing_centroid"], float))])
                cuv, _ = _project(cam, pts)
                if cuv is not None:
                    dots = {f: tuple(int(x) for x in cuv[i]) for i, f in enumerate(names)}
                    if executor.is_contact_posture(post[0]):
                        cv2.line(im, dots["thumb"], tuple(int(x) for x in cuv[-1]), (0, 255, 255), th)
                    for q in dots.values():
                        cv2.circle(im, q, 3 * th, (0, 255, 255), -1)
            u, v = (int(x) for x in uv[0])
            cv2.circle(im, (u, v), 8 * th, (0, 0, 255), th)
            cv2.drawMarker(im, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 6 * th, th)
            # a 1 cm bar at the reference point's distance, along the image's x
            if ablation == "no_depth":
                ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                out.append(Image(img.camera, enc.tobytes() if ok else img.jpeg, img.width, img.height))
                continue
            z = float(pc[0, 2])
            px_per_cm = float(cam.K[0, 0]) * 0.01 / max(z, 1e-3)
            x0, y0 = 20, im.shape[0] - 25
            cv2.line(im, (x0, y0), (x0 + int(round(px_per_cm)), y0), (255, 255, 255), 2 * th)
            cv2.putText(im, f"1 cm at the ref. point ({z * 100:.0f} cm away)", (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4 * th, (255, 255, 255), max(1, th // 2))
            ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            out.append(Image(img.camera, enc.tobytes() if ok else img.jpeg, img.width, img.height))
        except Exception:  # noqa: BLE001 - marks are a convenience; the raw image then goes as it is
            out.append(img)
    return out
