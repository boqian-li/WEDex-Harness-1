<div align="center">

# WEDex Harness

**A shared harness for testing how language models use two arms and ten fingers.**

[![Blog](https://img.shields.io/badge/Blog-worldengine.ai%2Fwedex-1A5FB4)](https://worldengine.ai/wedex/)
[![arXiv](https://img.shields.io/badge/arXiv-coming_soon-B31B1B?logo=arxiv&logoColor=white)](#-citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-6A655D)](LICENSE)

<a href="https://worldengine.ai/wedex/"><img src="docs/media/demo.gif" width="100%" alt="Scenes from the short film on the real robot: unscrewing a light bulb, dropping coins into a bank, serving bread with tongs, clicking a pen one-handed, folding a towel, tying a knot and writing Hi on a whiteboard"></a>

Clips from <i>Who Am I?</i> · <a href="https://worldengine.ai/wedex/">Watch the short film</a>

</div>

Seven models took on [33 tasks](tasks/README.md) with a real robot, from putting fruit in a bowl to tying a knot. This repository includes the prompt, 15 tools, motion checks and scoring code used in [WEDex](https://worldengine.ai/wedex/). Try the harness in MuJoCo, then connect it to your own robot through a Python adapter.

**[1. Run the demo](#1-run-the-keyboard-demo)** · **[2. Use your API key](#2-run-with-your-own-model)** · **[3. Connect your robot](#3-connect-your-robot)** · [Tasks](tasks/README.md) · [Documentation](#-documentation)

## 🏆 Results

| Model | Success rate | Step completion | Tasks solved |
|---|---:|---:|---:|
| GPT-6.3 Astra | **45.2%** | **61.5%** | **22** / 33 |
| GPT-6.2 Astra | 35.5% | 49.9% | 21 / 33 |
| GPT-6.2 Sol | 20.3% | 39.5% | 14 / 33 |
| Claude Fable 5.2 | 17.9% | 32.9% | 12 / 33 |
| Gemini 4 Neon | 15.5% | 33.5% | 11 / 33 |
| Claude Opus 5.5 | 9.1% | 20.6% | 9 / 33 |
| Gemini 4 Carbon | 4.8% | 18.3% | 3 / 33 |

Each model gets 10 trials per task on hardware with the full harness and high reasoning effort. A task counts as solved if the model succeeds at least once. [Explore the results, ablations and recordings](https://worldengine.ai/wedex/).

## 🧠 How it works

On each turn the model sees images from the head and both wrist cameras, the robot state and the last turn’s results. It can make up to six tool calls. Only one can move the robot. For example, the model can locate a key, save the melody and move a fingertip in one turn. The harness checks the motion and reports where the finger stopped.

| Tools | What they do |
|---|---|
| `scan_scene`, `locate`, `measure_object` | Segment and measure the objects on the table, find a 3D point from pixels, measure an object or one of its parts. |
| `move_palm`, `move_both`, `set_arm_joints` | Move a chosen point of one hand or of both hands to a target, or set the seven joints of an arm. |
| `set_hand_shape`, `close_hand`, `set_hand_joints`, `move_fingertip` | Choose a posture from the hand library, close it until the fingers stop, set finger joints directly or move a fingertip. |
| `note`, `recall`, `posture_sheet` | Keep a short memo, look again at earlier images, view the drawing of a posture. |
| `done`, `give_up` | Report success, or stop because the task cannot be done. |

[Follow a turn](docs/harness.md) · [System prompt](prompts/system.v4.md) · [Hand postures](prompts/postures_v3.jpg) · [Tool definitions](we_harness/tools.py) · [Context](we_harness/context.py) · [Execution](we_harness/actions.py) · [Motion planning](we_harness/paths.py) · [Posture library](we_robot/hands/library.py)

## 1. Run the keyboard demo

Start with a **local script**. No API key or hardware is needed. Four colored lights show a melody. The script reads the first camera image, plays the notes from memory, presses the two outer keys together and lifts both fingers.

Install [uv](https://docs.astral.sh/uv/) and an OpenGL runtime (EGL on headless Linux). Use Python 3.11 or later. To record video, install FFmpeg with libx264 and AAC. Run from the repository root.

```sh
uv sync --locked
uv run --locked python scripts/download_assets.py
uv run --locked python -m we_harness sim --video --out outputs/keys
```

Open `outputs/keys/keyboard.mp4` and look for `"ok": true` in `outputs/keys/simulation.json`. Omit `--video` to skip FFmpeg. For another melody and keyboard position, add `--seed 17` and choose a fresh `--out` path.

[Watch the recordings](examples/keyboard/README.md) · [Install assets offline](docs/assets.md#offline-installation) · [Verify the installation](docs/configuration.md#verify-the-installation)

## 2. Run with your own model

Keep the same keyboard and let the model choose its moves. This Bash example uses GPT-6.3 Astra. It prompts for an OpenAI API key without echoing it. Both the protocol check and the run use paid requests. The demo starts only if the check passes.

```bash
(
  read -rsp 'OpenAI API key: ' OPENAI_API_KEY || exit 1
  printf '\n'
  export OPENAI_API_KEY
  uv run --locked python -m we_harness.preflight --model astra-6-3-high &&
    uv run --locked python -m we_harness sim --model astra-6-3-high \
      --video --out outputs/free
)
```

Watch `outputs/free/keyboard.mp4`. In `simulation.json`, `task_success` tells you whether the robot played the melody and chord correctly and released the keys. The `outcome` field tells you how the run ended. For example, `model_done` means the model claimed success. The default budget is 40 minutes. Add `--max-decisions 20` to the simulation command for a shorter trial.

For a guided run, add `--tool-tour` and use a new output directory. The prompt asks the model to try specific tools while it plays. See [model setup](docs/models.md#choose-a-client) for Claude, Gemini and other presets.

## 3. Connect your robot

Replace the [MuJoCo adapter](we_harness/backends/reference.py) with a Python adapter for your controller. You supply the drivers, camera streams, hand–eye calibration and operator controls. The full set of 15 tools uses joint trajectories, calibrated depth and segmentation.

1. [Choose an interface](docs/backend.md#integration-order) and [configure your station](configs/hardware-example/README.md).
2. [Check the camera views](docs/backend.md#check-the-views) with motion disabled.
3. [Check the model protocol](docs/models.md#full-protocol-check) with the same model and harness preset.
4. [Run a task from your controller](docs/backend.md#wire-a-trial-in-python) using the [Python example](examples/integration.py).

> [!WARNING]
> Before enabling motion, verify the [hardware safeguards](docs/backend.md#hardware-safety). Your controller must enforce limits and protective stops independently. Keep an operator at the emergency stop during physical trials.

## 🧩 Tasks and scoring

The [33 physical tasks](tasks/README.md) include a starting photo, an instruction and a scoring rubric. The 19 starred tasks also appear in the ablations. The keyboard is a separate simulation demo with automatic scoring.

For a physical trial, review the saved frames, mark each step and judge the final outcome in `label.json`. Then [refresh the metrics and compare runs](docs/metrics.md#review-a-physical-run). Keep run directories private. They contain images, prompts and model replies.

## 📚 Documentation

| Guide | Covers |
|---|---|
| [How the harness works](docs/harness.md) | Decision loop, memory, time limits and outcomes |
| [Robot assets](docs/assets.md) | Mesh sources, installation, offline setup, kinematics check, optional SAM 2.1 |
| [Model settings](docs/models.md) | Presets, API clients, protocol checks, reasoning-effort presets |
| [Configure a run](docs/configuration.md) | Harness presets and ablations, motion and grasp settings, simulation |
| [Score a run](docs/metrics.md) | Simulation results, human labels, metrics and run comparisons |
| [Connect a backend](docs/backend.md) | Backend interface, hardware safety, contact feedback, coordinate conventions |
| [Set up a physical robot](configs/hardware-example/README.md) | Station files, table and depth fit, hand mounts, joint corrections |
| [Keyboard recordings](examples/keyboard/README.md) | The three recorded runs and how to reproduce them |

## 📝 Citation

If you use WEDex, please cite the project. We’ll add the paper’s arXiv entry when it is available.

```bibtex
@misc{wedex2026,
  title   = {{WEDex}: Can Frontier Models Control Two Dexterous Hands in the Real World?},
  author  = {{WorldEngine Team}},
  url     = {https://worldengine.ai/wedex/},
  year    = {2026}
}
```

## 📄 License

WEDex Harness is released under the [MIT License](LICENSE). Files downloaded by the installer, such as the robot meshes, SAM 2.1 weights and the Wuji SDK, remain under the terms of their publishers.
