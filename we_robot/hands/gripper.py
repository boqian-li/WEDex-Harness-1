"""Gripper-like interface for the Wuji Hand 2: one number, the opening width.

    g = Gripper()
    g.joints_deg("right", 60)    # open to 60 mm
    g.joints_deg("right", 0)     # "close": the narrowest checked width
    g.width_range("right")       # (5.8, 105.4): thumb tip to index tip (pinch_pad)

For harnesses and models that only know a parallel gripper. It maps width to
ONE fixed posture of the library (`DEFAULT_POSTURE`), so a gripper action means
the same finger motion for every harness. Widths below the posture's range are
the commanded "fully closed" width (a gripper closes as far as it can); above
it, refused. Whether a closed hand is holding something is not decided here.

The gripper.v1 interface defaults to `pinch_pad` for fingertip contact.
"""

from __future__ import annotations

import numpy as np

from we_robot.hands.library import PostureError, PostureLibrary

#: pinch_pad brings the fingertips together. pinch_side uses the side of the index finger.
DEFAULT_POSTURE = "pinch_pad"
INTERFACE_VERSION = "gripper.v1 (pinch_pad)"


class Gripper:
    def __init__(self, library: PostureLibrary | None = None, posture: str = DEFAULT_POSTURE):
        self.library = library or PostureLibrary.load()
        self.posture = self.library.get(posture, hidden_ok=True)   # pinch_pad is hidden from the model
        if self.posture.param != "aperture_mm":
            raise PostureError(f"gripper posture must be parameterised by aperture, not {self.posture.param}")

    def _table(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """(tip gaps ascending, posture parameter at each): the library keys the posture by its contact opening;
        the gripper width stays the thumb-index fingertip distance (gripper.v0/v1), read from each keyframe."""
        t = (self.posture.tip_gaps or {}).get(side)
        if not t:                       # a v1 library: the parameter was the fingertip distance itself
            lo, hi = self.posture.range(side)
            return np.array([lo, hi]), np.array([lo, hi])
        t = sorted(t, key=lambda x: x[1])
        gaps, params = np.array([g for _, g in t]), np.array([p for p, _ in t])
        if np.any(np.diff(gaps) <= 0) or np.any(np.diff(params) <= 0):
            raise PostureError(f"{self.posture.name}: fingertip distance is not monotone along the posture")
        return gaps, params

    def width_range(self, side: str) -> tuple[float, float]:
        gaps, _ = self._table(side)
        return float(gaps[0]), float(gaps[-1])

    def param_for(self, side: str, width_mm: float) -> float:
        """The posture parameter (its contact opening) at this gripper width (fingertip distance);
        below the narrowest width: the posture's closed end."""
        gaps, params = self._table(side)
        return float(np.interp(max(float(width_mm), float(gaps[0])), gaps, params))

    def joints_deg(self, side: str, width_mm: float) -> np.ndarray:
        lo, hi = self.width_range(side)
        w = float(width_mm)
        if w > hi + 1e-6:
            raise PostureError(f"gripper width {w:g} mm is wider than the hand opens ({hi:g} mm)")
        gaps, params = self._table(side)
        return self.library.joints_deg(side, self.posture.name, float(np.interp(max(w, lo), gaps, params)))
