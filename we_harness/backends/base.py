"""The robot interface: snapshots and small steps.

A backend executes ONE small step at a time (an arm displacement of at most a
few cm / 10 deg, or a hand joint target) and reports what happened; the
harness (actions.py) composes tool calls out of steps and judges arrival,
contact and stalls from the measured snapshots. On a real rig every step goes
through the step service and its safety gate; a refused step comes back with
the gate's reason, unexecuted.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from we_harness.types import Image

SIDES = ("left", "right")


@dataclass
class Camera:
    name: str
    K: np.ndarray                 # 3x3
    distortion: np.ndarray        # OpenCV
    width: int
    height: int
    T_world_optical: np.ndarray   # 4x4, base frame (x right, y down, z forward optical)


@dataclass
class Snapshot:
    t: float
    tcp_p: dict[str, np.ndarray]          # base frame, m
    tcp_q: dict[str, np.ndarray]          # wxyz
    hand_deg: dict[str, np.ndarray]       # 20 measured joints per side
    cameras: dict[str, Camera]
    images: list[Image]
    table_z: float
    faults: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepOutcome:
    executed: bool
    refusal: str = ""            # the gate's / executor's reason when not executed
    safety_stop: bool = False    # the gate latched: the episode must end
    detail: dict[str, Any] = field(default_factory=dict)


class Backend(ABC):
    name = "backend"
    supports_probe = False  # opt in only with measured TCP feedback and safe incremental stops
    #: per-step limits the harness must respect when composing a motion
    max_step_m = 0.03
    max_step_deg = 10.0
    #: the station safety envelope (dict) the gate uses; supplied and enforced by the adapter
    envelope: dict[str, Any] | None = None
    envelope_path: str | None = None

    @abstractmethod
    def snapshot(self, with_images: bool = True) -> Snapshot: ...

    @abstractmethod
    def step_arm(self, side: str, dp: np.ndarray, rot_deg: np.ndarray, note: str = "") -> StepOutcome:
        """Translate the TCP by dp (base frame, m) and rotate it by rot_deg
        (rotation vector, deg, about the TCP)."""

    @abstractmethod
    def step_hand(self, side: str, joints_deg: np.ndarray, note: str = "") -> StepOutcome: ...

    @abstractmethod
    def step_arm_hand(self, side: str, dp: np.ndarray, rot_deg: np.ndarray, joints_deg: np.ndarray,
                      note: str = "") -> StepOutcome:
        """One step that moves the TCP AND sets the hand target together
        (checked and executed as one; used to keep a grasp reference point
        still while the posture changes)."""

    table_plane: tuple[float, float, float] | None = None   # (slope_x, slope_y, z0): z = z0 + sx*x + sy*y

    def set_table_plane(self, plane) -> None:
        """The station's fitted table plane (envelope `table_plane`), or None for flat at table_z."""
        self.table_plane = plane

    def table_at(self, x: float, y: float) -> float:
        p = self.table_plane
        return self.table_z if not p else p[2] + p[0] * x + p[1] * y

    def hold_where_it_is(self, side: str, note: str = "") -> StepOutcome:
        """Stop pushing after a stop (hold the measured arm pose); backends that re-anchor anyway do nothing."""
        return StepOutcome(True, "", False, {})

    def holding_offset(self, side: str) -> np.ndarray:
        """The arm's steady holding error (rad, 7 joints) a joint command carries; zeros when the backend has none."""
        return np.zeros(7)

    def finger_over_table(self, side: str, hands_deg) -> list[tuple[str, float]] | None:
        """For each hand command (20 joint angles, degrees) of `side`, with both arms and the other hand as they are:
        the lowest finger part and its height over the table (m), on the same model the robot's own step check uses.
        None when the backend has no such model."""
        return None

    def near_joint_limits(self, side: str, margin_deg: float = 10.0) -> list[str]:
        """Arm joints of `side` within margin_deg of a limit, as text (empty when unknown)."""
        return []

    def describe(self) -> dict[str, Any]:
        return {"backend": self.name, "max_step_m": self.max_step_m, "max_step_deg": self.max_step_deg,
                "envelope": self.envelope_path}

    def close(self) -> None:
        pass
