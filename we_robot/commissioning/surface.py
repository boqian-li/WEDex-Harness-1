"""Fit the table from five board placements, then correct raw head depth."""
import cv2
import numpy as np

from . import array, depth_transform, plane


def grid_corners(root, row, cam):
    """Find the inner corners of a regular checkerboard in one head image."""
    cols, rows = row["inner_corners"]
    if any(type(n) is not int or n < 3 for n in (cols, rows)):
        raise ValueError("Specify inner corners as [columns, rows]")
    pitch = array(row, "square_m", ()).item()
    img = cv2.imread(str(root / row["image"]), cv2.IMREAD_GRAYSCALE)
    if pitch <= 0 or img is None or img.shape != (cam.height, cam.width):
        raise ValueError("Check the board pitch and head image resolution")
    ok, uv = cv2.findChessboardCornersSB(img, (cols, rows))
    if not ok:
        raise ValueError("Could not identify the entire checkerboard")
    xy = np.mgrid[:cols, :rows].T.reshape(-1, 2)
    return dict(xy_m=(xy - xy.mean(0)) * pitch, uv_px=uv.reshape(-1, 2),
                thickness_m=row["thickness_m"])


def board_point(record, cam):
    """Printed face centred at the board origin, metres. Corners paired with RGB pixels."""
    xy = np.asarray(record["xy_m"], float)
    uv = np.asarray(record["uv_px"], float)
    thickness = array(record, "thickness_m", ()).item()
    if (len(xy) < 4 or xy.shape != (len(xy), 2) or xy.shape != uv.shape or
            not np.isfinite([xy, uv]).all() or thickness < 0 or np.linalg.matrix_rank(xy - xy.mean(0)) < 2):
        raise ValueError("Invalid board corners or thickness")
    obj = np.column_stack((xy, np.zeros(len(xy))))
    ok, r, t = cv2.solvePnP(obj, uv, cam.K, cam.distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or t[2, 0] <= 0:
        raise ValueError("Failed to locate board")
    predicted = cv2.projectPoints(obj, r, t, cam.K, cam.distortion)[0].reshape(-1, 2)
    normal = cam.T_world_optical[:3, :3] @ cv2.Rodrigues(r)[0][:, 2]
    if np.linalg.norm(predicted - uv, axis=1).mean() > 1 or abs(normal[2]) < np.cos(np.radians(2.9)):
        raise ValueError("Check corner reprojection and board tilt")
    centre = (cam.T_world_optical @ np.r_[t.ravel(), 1])[:3]
    return centre - np.sign(normal[2]) * thickness * normal


def table(measurements, env, cam, root=None):
    pts = measurements.get("table_points_m")
    if measurements.get("boards"):
        if pts:
            raise ValueError("Choose either board corners or measured surface points")
        pts = [board_point(grid_corners(root, row, cam) if "image" in row else row, cam)
               for row in measurements["boards"]]
    p = array({"points": pts}, "points", (5, 3))
    xy, z = p[:, :2], p[:, 2]
    if (np.linalg.norm(xy[0] - xy[-1]) > .12 or abs(z[0] - z[-1]) >= .004 or
            np.linalg.svd(xy - xy.mean(0), compute_uv=False)[1] / np.sqrt(len(xy)) < .04):
        raise ValueError("Spread placements across the table and repeat the centre")
    m = np.column_stack((xy, np.ones(len(xy))))
    coef = np.linalg.lstsq(m, z, rcond=None)[0]
    residual = z - m @ coef
    if np.ptp(residual) >= .004 or np.max(np.abs(coef[:2])) >= .05:
        raise ValueError("Check placement residuals and table tilt")
    lo = array(env, "box_min", (3,))
    hi = array(env, "box_max", (3,))
    high = coef[2] + np.maximum(lo[:2] * coef[:2], hi[:2] * coef[:2]).sum()
    ref = round(float(max(high, max(z))), 3)
    # Keep the configured vertical margin when replacing an earlier measurement.
    if env["table_z"] is not None:
        margin = lo[2] - array(env, "table_z", ()).item()
        if margin < 0:
            raise ValueError("Previous workspace extends below table_z")
        lo[2] = ref + margin
    elif lo[2] < ref:
        raise ValueError("Review the workspace lower bound against the measured table")
    result = dict(env, box_min=lo.tolist(), table_z=ref,
                  table_plane=dict(zip(("slope_x", "slope_y", "z0"), coef.tolist())))
    return result, {"points_m": p.tolist(), "residual_mm": (residual * 1000).tolist()}


def depth_scale(raw_frames, d, cam, env):
    """Use a clear table. Scale the ray from the depth optical centre, in the base frame."""
    t = cam.T_world_optical @ depth_transform(d)
    sx, sy, z0 = plane(env)
    normal = np.array([-sx, -sy, 1.])
    c = z0 - t[:3, 3] @ normal
    if c >= -.05:
        raise ValueError("Check depth camera pose relative to the table")
    h, w = d["height"], d["width"]
    y, x = np.mgrid[:h:2, :w:2]
    rays = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size))) @ np.linalg.inv(d["K"]).T
    rays = rays @ t[:3, :3].T
    samples = []
    for raw in raw_frames:
        if raw.shape != (h, w) or raw.dtype != np.uint16 or np.mean(raw > 0) < .3:
            raise ValueError("Expected a valid Z16 frame at the configured resolution")
        offsets = rays * (raw[::2, ::2].reshape(-1, 1) * d["depth_scale_m"])
        xy = offsets[:, :2] + t[:2, 3]
        a = offsets @ normal
        keep = ((np.abs(a - c) < .05) & (xy > env["box_min"][:2]).all(1)
                & (xy < env["box_max"][:2]).all(1))
        samples.append(a[keep])
    if sum(map(len, samples)) < 2000:
        raise ValueError("Need at least 2000 table samples")
    a = np.concatenate(samples)
    kept = a[np.abs(np.median(c / a) * a - c) < .012]
    if len(kept) < 2000:
        raise ValueError("Too few consistent depth samples")
    factor = round(float(np.median(c / kept)), 3)
    error = float(np.median(np.abs(factor * a - c)))
    if not .93 <= factor <= 1.05 or error > .004:
        raise ValueError("Check raw units, camera pose and table residuals")
    return factor, {"kept": len(kept), "samples": len(a), "median_error_mm": 1000 * error}
