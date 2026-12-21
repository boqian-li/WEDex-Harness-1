"""Public integration boundary for robot adapters."""
from .base import Backend, Camera, Snapshot, StepOutcome

__all__ = ["Backend", "Camera", "Snapshot", "StepOutcome"]
