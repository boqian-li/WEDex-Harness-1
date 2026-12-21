"""Run the full WEDex harness on the simulated keyboard."""
import argparse
import json
import os
from pathlib import Path
import sys

from . import HARNESS_ROOT, providers


def main(*, make_provider=None):
    if make_provider is None:
        make_provider = providers.make
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sim"])
    parser.add_argument("--out", type=Path, default=Path("outputs/sim"))
    parser.add_argument("--video", action="store_true", help="Save an H.264 video with FFmpeg")
    parser.add_argument("--task", choices=["keyboard"], default="keyboard", help=argparse.SUPPRESS)
    parser.add_argument("--segmentation", choices=["render", "sam2"], default="render")
    parser.add_argument("--tool-tour", action="store_true",
                        help="Ask the model to demonstrate perception, memory and hand tools on the keyboard")
    parser.add_argument("--seed", type=int, default=0, help="Vary the notes and keyboard position")
    parser.add_argument("--scene-config", type=Path, help="Local copy of configs/simulation.json")
    parser.add_argument("--reset-config", type=Path, help="Simulated starting pose")
    parser.add_argument("--harness", type=Path, default=HARNESS_ROOT / "configs/harness.v2.json",
                        help="Harness preset or a local JSON copy")
    models = HARNESS_ROOT / "configs/models"
    parser.add_argument("--max-decisions", type=int, help="Optional decision limit for a paid simulation")
    parser.add_argument("--model", choices=sorted(p.stem for p in models.glob("*.json")),
                        help="Use a paid model instead of the offline check")
    parser.add_argument("--deployment", type=Path, help="Local client settings")
    args = parser.parse_args()
    if args.tool_tour and not args.model:
        parser.error("--tool-tour requires --model")
    if args.max_decisions is not None and (args.max_decisions < 1 or not args.model):
        parser.error("--max-decisions needs a positive value and --model")
    if args.deployment and not args.model:
        parser.error("--deployment requires --model")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    robot = HARNESS_ROOT / "assets/local/robot.urdf"
    if not robot.is_file():
        parser.error("Run uv run --locked python scripts/download_assets.py first.")
    if args.out.exists():
        parser.error("Choose a new --out directory")
    os.environ["WEDEX_URDF"] = str(robot)
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    from .settings import check_play_mode
    try:
        check_play_mode(args.harness, has_model=bool(args.model), tool_tour=args.tool_tour)
    except ValueError as exc:
        parser.error(str(exc))
    from .runner import simulate
    client = None
    if args.model:
        try:
            cfg = json.loads((models / (args.model + ".json")).read_text())
            local = json.loads(args.deployment.read_text()) if args.deployment else None
            client = make_provider(cfg, deployment=local)
        except Exception as exc:
            parser.error(f"Client setup failed ({type(exc).__name__}). Check credentials and local settings.")
    report = simulate(args.out, provider=client, seed=args.seed, video=args.video,
                      scene_config=args.scene_config, task=args.task, segmentation=args.segmentation,
                      max_decisions=args.max_decisions, tool_tour=args.tool_tour,
                      config=args.harness, reset_config=args.reset_config)
    print(json.dumps(report))
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
