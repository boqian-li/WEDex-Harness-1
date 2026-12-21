"""Import these functions from your controller. Running this file sends no commands."""
import json
from pathlib import Path

from we_harness import HARNESS_ROOT
from we_harness.backends import Backend
from we_harness.metrics import write_metrics
from we_harness.providers.scripted import Scripted
from we_harness.runner import build_episode


def observe_only(backend: Backend, embodiment: dict, output: Path):
    """Use a simulator with a supplied URDF. The script requests no movement."""
    task = json.loads((HARNESS_ROOT / "tasks/tasks.json").read_text())[0]
    provider = Scripted([("give_up", {"reason": "Observation check only."})])
    try:
        episode = build_episode(backend=backend, provider=provider, output=output,
                                task=task["instruction"], task_id=task["id"], category=task["category"],
                                embodiment=embodiment, config=HARNESS_ROOT / "configs/harness.v2-no-depth.json")
        result = episode.run()
        write_metrics(output)
        return result
    finally:
        backend.close()
