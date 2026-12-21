"""Fit hand mount translation from wrist images.

The wrist camera and the hand are both fixed to the flange (Link7), so in the wrist image the model hand depends only
on the hand-eye extrinsic (Link7 -> camera), the URDF's hand mount and the finger joints: no arm kinematics, no
station kinematic correction. Over several hand shapes, ONE translation of the hand base that puts the model's
fingers onto the black glove is the mount's error (a finger zero or finger model error would differ between shapes).

Only the two directions across the image are measured well (the camera looks along the fingers): the hand-base x
(thumb side) and y (palm normal). The component along the fingers is reported, not adopted.

"""

from __future__ import annotations

import numpy as np

SCALE = 0.5            # image scale for the fit
CLIP_PX = 25.0         # a pixel's distance counts at most this much (a mis-segmented area cannot dominate)


def glove_mask(img: np.ndarray) -> np.ndarray:
    """The black glove: dark, unsaturated pixels, small specks removed and the knit's holes closed."""
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] < 75) & (hsv[..., 1] < 120)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))


def hand_points_link7(body, side: str, hand_rad) -> tuple[dict, np.ndarray]:
    """({body: points in the Link7 frame}, T_Link7_handbase) for these finger joints, from a we_robot.body model."""
    from we_robot.body import is_hand_part

    body._set({"left": np.zeros(7), "right": np.zeros(7)}, {side: np.asarray(hand_rad, float)})
    s = "L" if side == "left" else "R"
    i7 = body.m.body(f"Link7_{s}").id
    ib = body.m.body("l_base" if side == "left" else "r_base").id
    R7, t7 = body.d.xmat[i7].reshape(3, 3), body.d.xpos[i7]
    T7b = np.eye(4)
    T7b[:3, :3] = R7.T @ body.d.xmat[ib].reshape(3, 3)
    T7b[:3, 3] = R7.T @ (body.d.xpos[ib] - t7)
    return {n: (body._world(n) - t7) @ R7 for n, e in body.bodies.items()
            if e["side"] == side and is_hand_part(n)}, T7b


class Shot:
    """One wrist image of one hand with the joints it was taken at."""

    def __init__(self, img: np.ndarray, hand_rad, side: str, T7o, K, dist, body, name: str = ""):
        import cv2
        from we_robot.body import _is_finger

        self.name = name
        img = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        self.K = np.array(K, float).copy()
        self.K[:2] *= SCALE
        self.dist = np.array(dist, float)
        self.To7 = np.linalg.inv(np.asarray(T7o, float))
        pts, self.T7b = hand_points_link7(body, side, hand_rad)
        self.fing = np.vstack([p for n, p in pts.items() if _is_finger(n)])
        allp = np.vstack(list(pts.values()))
        self.surface = allp[::3]
        g = glove_mask(img)
        self.h, self.w = g.shape
        roi = np.zeros_like(g)
        uv = self.project(np.zeros(3), allp)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < self.w) & (uv[:, 1] >= 0) & (uv[:, 1] < self.h)
        roi[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] = 1
        self.g = g * cv2.dilate(roi, np.ones((61, 61), np.uint8))        # where the hand can be
        self.dt_out = cv2.distanceTransform((1 - self.g).astype(np.uint8), cv2.DIST_L2, 3)
        self.glove_px = int(self.g.sum())

    def project(self, t_hand_m, P) -> np.ndarray:
        """Image points (fit scale) of Link7-frame points P with the hand base moved by t (hand-base frame, m)."""
        import cv2

        p7 = P + self.T7b[:3, :3] @ np.asarray(t_hand_m, float)
        xc = p7 @ self.To7[:3, :3].T + self.To7[:3, 3]
        xc = xc[xc[:, 2] > 0.02]
        if not len(xc):      # a trial translation put every point behind the camera
            return np.zeros((0, 2))
        uv, _ = cv2.projectPoints(xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        return uv.reshape(-1, 2)

    def cost(self, t_hand_m) -> tuple[float, float]:
        """(fit cost, mean px of model finger points off the glove)."""
        import cv2

        uv = self.project(t_hand_m, self.fing[::3])
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < self.w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < self.h - 1)
        if ok.sum() < 50:
            return 1e3, 1e3
        u = uv[ok].astype(int)
        off = float(np.minimum(self.dt_out[u[:, 1], u[:, 0]], CLIP_PX).mean())
        mm = np.zeros((self.h, self.w), np.uint8)
        mm[u[:, 1], u[:, 0]] = 1
        dt_m = cv2.distanceTransform((1 - cv2.dilate(mm, np.ones((5, 5), np.uint8))).astype(np.uint8), cv2.DIST_L2, 3)
        gy, gx = np.nonzero(self.g)
        uncovered = float(np.minimum(dt_m[gy, gx], CLIP_PX).mean()) if len(gy) else 0.0
        return off + 0.5 * uncovered, off


def _solve(cost, starts_mm=((0, 0, 0), (6, 0, 0), (-6, 0, 0), (0, 6, 0), (0, -6, 0))) -> np.ndarray:
    from scipy.optimize import minimize

    best = min((minimize(lambda x: cost(np.asarray(x) / 1000), np.array(s, float), method="Powell",
                         options={"xtol": 0.05, "ftol": 1e-5, "maxfev": 3000}) for s in starts_mm), key=lambda r: r.fun)
    return np.asarray(best.x, float)


INLIER_MM = 4.0         # a shape whose own fit is further than this (x or y) from the median is left out
MIN_INLIERS = 3         # Require at least three fully visible shapes.


def _refine_xy(shot, initial_mm):
    """With finger-axis translation fixed, align the whole glove including the palm."""
    import cv2

    def overlap(xy):
        uv = shot.project(np.r_[xy, 0.] / 1000, shot.surface)
        ok = (uv >= 0).all(1) & (uv < (shot.w, shot.h)).all(1)
        x, y = uv[ok].astype(int).T
        mask = np.zeros_like(shot.g)
        mask[y, x] = 1
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        return np.count_nonzero(mask & shot.g) / max(1, np.count_nonzero(mask | shot.g))

    best = max((np.zeros(2), initial_mm[:2]), key=overlap)
    for step in (4., 2., 1., .5, .25):
        best = max((best + [x * step, y * step] for x in (-1, 0, 1) for y in (-1, 0, 1)), key=overlap)
    return best, overlap(best)


def fit_hand(shots: list[Shot], *, refine=False) -> dict:
    """The hand base's translation (mm, hand-base frame): each shape fitted on its own, the shapes that agree with the
    median (within INLIER_MM across the image) averaged. Only x (thumb side) and y (palm normal) are adopted; the
    component along the fingers is reported. Also in the Link7 frame, the frame the station file keeps."""
    own = np.array([_solve(lambda t, s=s: s.cost(t)[0]) for s in shots])
    diagnostics = {}
    if refine:
        diagnostics["initial_hand_base_mm"] = own.tolist()
        refined = [_refine_xy(s, v) for s, v in zip(shots, own)]
        own[:, :2] = [xy for xy, _ in refined]
        diagnostics["whole_glove_iou"] = [iou for _, iou in refined]
    med = np.median(own, axis=0)
    inl = [i for i, o in enumerate(own) if np.all(np.abs(o[:2] - med[:2]) <= INLIER_MM)]
    mean = own[inl].mean(axis=0) if inl else med
    adopted = np.array([mean[0], mean[1], 0.0])
    R7b = shots[0].T7b[:3, :3]
    return {
        **diagnostics,
        "hand_base_mm": np.round(mean, 2).tolist(),
        "adopted_hand_base_mm": np.round(adopted, 2).tolist(),
        "adopted_link7_mm": np.round(R7b @ adopted, 2).tolist(),
        "per_shot_hand_base_mm": {s.name: np.round(o, 1).tolist() for s, o in zip(shots, own)},
        "inliers": [shots[i].name for i in inl],
        "enough_inliers": len(inl) >= MIN_INLIERS,
        "spread_xy_mm": np.round(own[inl, :2].max(0) - own[inl, :2].min(0), 2).tolist() if inl else None,
        "off_glove_px_before": {s.name: round(s.cost(np.zeros(3))[1], 2) for s in shots},
        "off_glove_px_after": {s.name: round(s.cost(adopted / 1000)[1], 2) for s in shots},
        "glove_px": {s.name: s.glove_px for s in shots},
    }
