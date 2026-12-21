"""Import from your controller. This module never opens a device or enables motion."""
from collections.abc import Callable
import json
from pathlib import Path

from we_harness import HARNESS_ROOT
from we_harness.backends import Backend
from we_harness.metrics import LABEL_TEMPLATE, write_metrics
from we_harness.providers.base import Provider
from we_harness.providers.scripted import Scripted
from we_harness.runner import build_episode

CONFIG = HARNESS_ROOT / "configs"


def _task(task_id: str) -> dict:
    for task in json.loads((HARNESS_ROOT / "tasks/tasks.json").read_text()):
        if task["id"] == task_id:
            return task
    raise ValueError(f"Unknown task ID: {task_id}")


def observe_only(backend: Backend, embodiment: dict, output: Path):
    """Check the RGB views with motion disabled. The expected outcome is gave_up."""
    try:
        task = _task("T01")
        provider = Scripted([("give_up", {"reason": "Observation check only."})])
        episode = build_episode(
            backend=backend, embodiment=embodiment, provider=provider, output=Path(output),
            task=task["instruction"], task_id=task["id"], category=task["category"],
            config=CONFIG / "harness.v2-no-depth.json", mode="observation",
        )
        result = episode.run()
    finally:
        backend.close()
    write_metrics(output)
    return result


def run_trial(backend: Backend, embodiment: dict, provider: Provider, *, task_id: str,
              output: Path, authorize_start: Callable[[str, str], bool], repeat: int = 1,
              config: Path = CONFIG / "harness.v2.json"):
    """Run one physical task with a fresh adapter. The controller enforces each motion.

    authorize_start receives the task ID and instruction. It must return True for
    this trial. The caller supplies site authorization and a configured backend.
    Both helpers take ownership of the backend and close it on every exit.
    """
    try:
        output = Path(output)
        task = _task(task_id)
        if output.exists():
            raise FileExistsError(output)
        if authorize_start(task_id, task["instruction"]) is not True:
            raise PermissionError("Trial start declined")
        episode = build_episode(
            backend=backend, embodiment=embodiment, provider=provider, output=output,
            task=task["instruction"], task_id=task_id, category=task["category"],
            repeat=repeat, config=config,
        )
        result = episode.run()  # Model tool calls can now move the robot.
    finally:
        backend.close()

    # Keep the rubric out of the model context. Leave every judgment to the reviewer.
    label = dict(LABEL_TEMPLATE, task_id=task_id, category=task["category"],
                 steps=[{"name": step, "success": None} for step in task["steps"]])
    with (output / "label.json").open("x", encoding="utf-8") as stream:
        json.dump(label, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    write_metrics(output)
    return result
