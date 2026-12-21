"""Run the same SAM image predictor in a separate local Python environment."""
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

from we_harness import HARNESS_ROOT


class SamWorker:
    def __init__(self):
        python = Path(os.environ.get("WEDEX_SAM_PYTHON", HARNESS_ROOT / ".venv-perception/bin/python"))
        if not python.is_file():
            raise RuntimeError("Install the SAM environment described in docs/assets.md")
        env = {k: v for k, v in os.environ.items() if k in {
            "PATH", "HOME", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS"}}
        env.setdefault("OMP_NUM_THREADS", "2")
        self.proc = subprocess.Popen([python.absolute(),
                                      "-B", "-m", "we_harness.perception.local"],
                                     cwd=HARNESS_ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.calls = 0
        self.errors = 0
        if self.proc.stdout.readline().strip() != "ready":
            self.close()
            raise RuntimeError("SAM failed to load. Verify the environment and downloaded weights.")

    def _call(self, image, points, many):
        import cv2
        import numpy as np

        self.calls += 1
        try:
            request = dict(image=base64.b64encode(image).decode(), points=np.asarray(points, float).tolist(), many=many)
            self.proc.stdin.write(json.dumps(request)+"\n")
            self.proc.stdin.flush()
            result = json.loads(self.proc.stdout.readline())
            result["masks"] = [cv2.imdecode(np.frombuffer(base64.b64decode(m), np.uint8), 0) > 127
                               for m in result.pop("masks_png_b64")]
            return result
        except Exception:
            self.errors += 1
            raise

    def segment(self, jpeg, points):
        return self._call(jpeg, points, False)

    def segment_many(self, jpeg, points):
        return self._call(jpeg, points, True)

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()
        self.proc.stdout.close()


if __name__ == "__main__":
    from . import sam_service
    sam_service._load()
    print("ready", flush=True)
    for line in sys.stdin:
        item = json.loads(line)
        jpeg, points = base64.b64decode(item["image"]), item["points"]
        data = (sam_service.segment_many(jpeg, points) if item["many"] else
                sam_service.segment(jpeg, points, [1]*len(points)))
        print(json.dumps(data), flush=True)
