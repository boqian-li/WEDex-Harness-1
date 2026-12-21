"""Quick checks use digit cards. Full checks run the selected harness in MuJoCo."""
import argparse
import json
import secrets
import os
from pathlib import Path

import cv2
import numpy as np

from . import HARNESS_ROOT, providers
from .context import EpisodeContext
from .providers.scripted import Scripted
from .tools import toolset, validate
from .types import Image, Observation, ToolResult


def _digit(label, digit):
    pixels = np.full((224, 224, 3), 250, dtype=np.uint8)
    cv2.putText(pixels, digit, (51, 176), cv2.FONT_HERSHEY_SIMPLEX, 6, (20, 20, 20), 10, cv2.LINE_AA)
    return Image(label, cv2.imencode(".jpg", pixels)[1].tobytes(), 224, 224)


def run(provider=None):
    """Exercise the provider wire format and context rotation without executing tools."""
    code = "".join(secrets.choice("123456789") for _ in range(3))
    receipt = str(1000 + secrets.randbelow(9000))
    images = [_digit(f"card_{i}", digit) for i, digit in enumerate(code, 1)]
    checks = [
        ("images", "note", "text", code, "Read the three images in order. Call note with exactly the three digits."),
        ("tool_result", "note", "text", receipt, "Call note with only the receipt number from the previous tool result."),
        ("continuation", "note", "text", code, "Call note again with the original three digits from the images."),
        ("rotation", "done", "claim", receipt, "Find the receipt from decision 1 in the decision log. Call done with only that number."),
    ]
    is_api = provider is not None and not isinstance(provider, Scripted)
    if provider is None:
        provider = Scripted([(name, {field: value}) for _, name, field, value, _ in checks])
    tools = toolset("multifinger")
    specs = {t["name"]: t for t in tools}
    ctx = EpisodeContext("Follow the most recent observation. Each image shows a single digit.")
    system = "This is an interface check. Make exactly one requested tool call per turn. Use only note or done."
    report = {"mode": "api" if is_api else "scripted", "ok": False, "checks": {},
              "requests": 0, "usage": {}, "segments": 0}
    for i, (stage, name, field, value, instruction) in enumerate(checks, 1):
        obs = Observation(i, images if i == 1 else [], instruction, {})
        if i == 1:
            ctx.begin(obs)
        else:
            ctx.advance(obs)
        report["segments"] = len(ctx.segments)
        report["requests"] += 1
        try:
            answer = provider.complete(system, tools, ctx.messages(), ctx.current.index)
        except Exception as exc:
            # Never print vendor exception text, request headers or credentials.
            report.update(failed=stage, error=type(exc).__name__)
            return report
        for k, v in answer.usage.items():
            if isinstance(v, (int, float)):
                report["usage"][k] = report["usage"].get(k, 0) + v
        calls = answer.tool_calls
        if len(calls) != 1 or calls[0].name != name or not isinstance(calls[0].arguments, dict):
            report.update(failed=stage, error="unexpected_tool_call")
            return report
        call = calls[0]
        if validate(specs[name], call.arguments):
            report.update(failed=stage, error="invalid_arguments")
            return report
        if call.arguments.get(field) != value or ctx.current.index != (i - 1) // 3:
            report.update(failed=stage, error="unexpected_answer_or_segment")
            return report
        report["checks"][stage] = True
        text = f"Receipt number {receipt}" if i == 1 else "Recorded"
        ctx.record(answer, [ToolResult(call.id, name, True, {}, text)], i)
    report["ok"] = True
    return report


def main(*, make_provider=None):
    if make_provider is None:
        make_provider = providers.make
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(p.stem for p in (HARNESS_ROOT / "configs/models").glob("*.json")),
                        help="Contact this API using its shipped preset. May incur charges.")
    parser.add_argument("--deployment", help="Local JSON file with connection settings for this model")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--harness", type=Path, help="Harness config for a full check")
    parser.add_argument("--scene-config", type=Path)
    parser.add_argument("--reset-config", type=Path)
    args = parser.parse_args()
    if args.mode == "full":
        robot = HARNESS_ROOT / "assets/local/robot.urdf"
        if not robot.is_file():
            parser.error("Install the simulation assets with scripts/download_assets.py first.")
        os.environ["WEDEX_URDF"] = str(robot)
        if os.name == "posix" and not os.environ.get("DISPLAY"):
            os.environ.setdefault("MUJOCO_GL", "egl")
    elif args.harness or args.scene_config or args.reset_config:
        parser.error("Custom harness, scene and reset inputs require --mode full")
    if args.deployment and not args.model:
        parser.error("--deployment requires --model")
    client = None
    if args.model:
        cfg = json.loads((HARNESS_ROOT / "configs/models" / (args.model + ".json")).read_text())
        try:
            local = json.loads(Path(args.deployment).read_text()) if args.deployment else None
            client = make_provider(cfg, deployment=local)
        except Exception as exc:
            print(json.dumps({"mode": "api", "ok": False, "failed": "setup", "error": type(exc).__name__}))
            return 1
    if args.mode == "full":
        from .full_check import run_full
        report = run_full(client, args.harness or HARNESS_ROOT / "configs/harness.v2.json",
                          args.scene_config, args.reset_config)
    else:
        report = run(client)
    print(json.dumps(report))
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
