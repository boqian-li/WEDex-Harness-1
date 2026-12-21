"""Client of the local segmentation service (we_harness.perception.sam_service)."""

from __future__ import annotations

import base64
import json
import os
import urllib.request

import numpy as np

URL = os.environ.get("WE_SEGMENT_URL", "http://127.0.0.1:8770")


def segment(jpeg: bytes, points, timeout_s: float = 20.0) -> dict:
    """Masks (list of H x W bool), scores, areas, seconds for one point prompt on an image. Raises on failure."""
    import cv2

    body = json.dumps({"jpeg_b64": base64.b64encode(jpeg).decode(), "points": [[float(u), float(v)] for u, v in points],
                       "labels": [1] * len(points)}).encode()
    req = urllib.request.Request(URL + "/segment", data=body, headers={"Content-Type": "application/json"}, method="POST")
    res = json.loads(urllib.request.urlopen(req, timeout=timeout_s).read())
    if "error" in res:
        raise RuntimeError(res["error"])
    res["masks"] = [cv2.imdecode(np.frombuffer(base64.b64decode(m), np.uint8), cv2.IMREAD_GRAYSCALE) > 127
                    for m in res.pop("masks_png_b64")]
    return res


def segment_many(jpeg: bytes, points, timeout_s: float = 60.0) -> dict:
    """One prompt per point: the best mask of each (list of H x W bool) and its score. Raises on failure."""
    import cv2

    body = json.dumps({"jpeg_b64": base64.b64encode(jpeg).decode(), "points": [[float(u), float(v)] for u, v in points]}).encode()
    req = urllib.request.Request(URL + "/segment_many", data=body, headers={"Content-Type": "application/json"}, method="POST")
    res = json.loads(urllib.request.urlopen(req, timeout=timeout_s).read())
    if "error" in res:
        raise RuntimeError(res["error"])
    res["masks"] = [cv2.imdecode(np.frombuffer(base64.b64decode(m), np.uint8), cv2.IMREAD_GRAYSCALE) > 127
                    for m in res.pop("masks_png_b64")]
    return res
