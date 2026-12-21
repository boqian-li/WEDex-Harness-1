"""Segmentation service (SAM 2.1, point prompts) for `measure_object`.

Runs in a separate environment with torch and transformers. The model stays in memory.
The server listens on loopback and handles one request at a time.

    python -m we_harness.perception.sam_service --port 8770

POST /segment {"jpeg_b64": ..., "points": [[u, v], ...], "labels": [1, ...]}
  -> {"masks_png_b64": [...3], "scores": [...], "areas": [...], "seconds": ..., "model": ...}
All points form ONE prompt (positive points on the same object); multimask output gives three alternatives.
POST /segment_many {"jpeg_b64": ..., "points": [[u, v], ...]} -> one prompt PER point: {"masks_png_b64": [...n], "scores": [...n]}
GET /health -> {"ok": true, "model": ..., "device": ...}
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pathlib import Path

_LOCAL = Path(__file__).resolve().parents[2] / "assets/local/sam2"
_CUSTOM_MODEL = os.environ.get("WEDEX_SAM_MODEL") or os.environ.get("WE_SAM_MODEL")
MODEL = _CUSTOM_MODEL or str(_LOCAL)
MODEL_LABEL = "custom" if _CUSTOM_MODEL else "facebook/sam2.1-hiera-small"
_state: dict = {}
_lock = threading.Lock()


def _load():
    if "model" in _state:
        return
    import torch
    from transformers import Sam2Model, Sam2Processor

    if MODEL == str(_LOCAL):
        from scripts.download_assets import verify
        if not _LOCAL.exists():
            raise FileNotFoundError("Run python scripts/download_assets.py --sam2 first")
        verify(_LOCAL, "sam2")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _state["processor"] = Sam2Processor.from_pretrained(MODEL, local_files_only=True)
    _state["model"] = Sam2Model.from_pretrained(MODEL, local_files_only=True).to(dev).eval()
    _state["device"] = dev


def segment(jpeg: bytes, points, labels) -> dict:
    import numpy as np
    import torch
    from PIL import Image

    _load()
    t0 = time.time()
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    proc, model = _state["processor"], _state["model"]
    inputs = proc(images=img, input_points=[[[[float(u), float(v)] for u, v in points]]],
                  input_labels=[[[int(x) for x in labels]]], return_tensors="pt").to(_state["device"])
    with torch.inference_mode():
        out = model(**inputs, multimask_output=True)
    masks = proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0][0]   # (3, H, W)
    scores = out.iou_scores.cpu().numpy().reshape(-1).tolist()
    enc, areas = [], []
    for m in masks.numpy().astype(bool):
        buf = io.BytesIO()
        Image.fromarray((m * 255).astype(np.uint8)).save(buf, format="PNG")
        enc.append(base64.b64encode(buf.getvalue()).decode())
        areas.append(int(m.sum()))
    return {"masks_png_b64": enc, "scores": [round(float(s), 3) for s in scores], "areas": areas,
            "seconds": round(time.time() - t0, 3), "model": MODEL_LABEL}


def segment_many(jpeg: bytes, points) -> dict:
    """One prompt PER point: for each, the best of the three candidate masks."""
    import numpy as np
    import torch
    from PIL import Image

    _load()
    t0 = time.time()
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    proc, model = _state["processor"], _state["model"]
    enc, scores = [], []
    for k in range(0, len(points), 64):          # prompts in batches (GPU memory)
        batch = points[k:k + 64]
        inputs = proc(images=img, input_points=[[[[float(u), float(v)]] for u, v in batch]],
                      input_labels=[[[1] for _ in batch]], return_tensors="pt").to(_state["device"])
        with torch.inference_mode():
            out = model(**inputs, multimask_output=True)
        masks = proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]   # (n, 3, H, W)
        iou = out.iou_scores.cpu().numpy().reshape(len(batch), -1)
        for i in range(len(batch)):
            b = int(np.argmax(iou[i]))
            buf = io.BytesIO()
            Image.fromarray((masks[i, b].numpy().astype(bool) * 255).astype(np.uint8)).save(buf, format="PNG")
            enc.append(base64.b64encode(buf.getvalue()).decode())
            scores.append(round(float(iou[i, b]), 3))
    return {"masks_png_b64": enc, "scores": scores, "seconds": round(time.time() - t0, 3), "model": MODEL_LABEL}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, doc: dict) -> None:
        body = json.dumps(doc).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            with _lock:
                _load()
            self._send(200, {"ok": True, "model": MODEL_LABEL, "device": _state.get("device")})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path not in ("/segment", "/segment_many"):
            self._send(404, {"error": "not found"})
            return
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            pts = req["points"]
            labels = req.get("labels") or [1] * len(pts)
            t_wait = time.time()
            with _lock:   # one request at a time
                queue_s = time.time() - t_wait
                res = (segment_many(base64.b64decode(req["jpeg_b64"]), pts) if self.path == "/segment_many"
                       else segment(base64.b64decode(req["jpeg_b64"]), pts, labels))
            res["queue_seconds"] = round(queue_s, 3)
            self._send(200, res)
        except Exception as e:  # noqa: BLE001 - report to the caller
            self._send(500, {"error": f"{type(e).__name__}: {e}"[:500]})

    def log_message(self, *a):  # quiet
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    with _lock:
        _load()
    print(f"sam_service: {MODEL_LABEL} on {_state['device']}, http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
