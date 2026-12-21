<div align="center">

# WEDex Harness

**An agent harness that lets frontier models control a two-armed robot with five-fingered hands, in MuJoCo or on real hardware.**

[![Blog](https://img.shields.io/badge/Blog-worldengine.ai%2Fwedex-1A5FB4)](https://worldengine.ai/wedex/)
[![arXiv](https://img.shields.io/badge/arXiv-coming_soon-B31B1B?logo=arxiv&logoColor=white)](#-citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-6A655D)](LICENSE)

<a href="https://worldengine.ai/wedex/"><img src="docs/media/demo.gif" width="100%" alt="Seven successful trials on the real robot: unscrewing a light bulb, dropping coins into a bank, serving bread with tongs, clicking a pen one-handed, folding a towel, tying a knot and writing Hi on a whiteboard"></a>

Seven successful trials from our short film <i>Who Am I?</i>, sped up. Watch the full film on the <a href="https://worldengine.ai/wedex/">blog</a>.

</div>

[WEDex](https://worldengine.ai/wedex/) is a real-world benchmark in which frontier models control a robot with two seven-axis arms and two five-fingered hands. This repository contains the harness every model ran with: the system prompt, 15 tools, motion and safety checks, context management, the 33 tasks with their rubrics, and the scoring code. Run it in MuJoCo, or connect your own robot.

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

Full harness at each provider's high reasoning setting, 10 trials per model on each of the 33 tasks. Rates are means over tasks with equal weight, and a task counts as solved after at least one success. The [blog](https://worldengine.ai/wedex/) has the intervals, ablations, costs and recordings.

## 🚀 Quick start

You need [uv](https://docs.astral.sh/uv/), Python 3.11 or later and an OpenGL runtime (EGL on headless Linux). FFmpeg with the libx264 and AAC encoders is needed only for `--video`. Run these commands from the repository root:

```sh
uv sync --locked
uv run --locked python scripts/download_assets.py
uv run --locked python -m we_harness sim --video --out outputs/keys
```

The installer downloads the robot meshes and assembles the robot. The last command runs a scripted player locally, without an API key. Four colored lights show the notes to play. The robot reads them, plays the notes in order from memory, then presses the two outer keys together. The lights go out as soon as a finger touches a key.

Open `outputs/keys/keyboard.mp4` to watch the run and check `outputs/keys/simulation.json` for `"ok": true`. Use a new output directory for each run. To change the notes and the keyboard position, add `--seed 17`. Omit `--video` to run without FFmpeg.

For mesh sources and offline installation, see [robot assets](docs/assets.md). To run the tests and the kinematics check, see [verify the installation](docs/configuration.md#verify-the-installation).

## 🤖 Run a model

Choose a [model preset](docs/models.md), set its credentials in your shell (for Astra 6.3, `OPENAI_API_KEY`) and run the [protocol check](docs/models.md#check-the-protocol) first. The following run calls the model API and incurs charges.

```sh
uv run --locked python -m we_harness sim --model astra-6-3-high \
  --video --out outputs/free
```

The model plays the same keyboard with the same tools as the scripted player. In free play, it chooses its own strategy. Add `--tool-tour` to ask it to try specific tools. See the [recordings and commands](examples/keyboard/README.md) for all three ways to play.

## 🧠 How it works

On each turn the model sees three camera views, the robot state and the feedback from its previous turn. It answers with one to six tool calls, and at most one of them can move the robot. Looking up a posture or measuring an object leaves the robot still. The harness checks each motion before it runs, and the robot then reports where it actually stopped. A run ends when the model reports success or gives up, or when the budget runs out (40 minutes by default).

| Tools | What they do |
|---|---|
| `scan_scene`, `locate`, `measure_object` | Segment and measure the objects on the table, find a 3D point from pixels, measure an object or one of its parts. |
| `move_palm`, `move_both`, `set_arm_joints` | Move a chosen point of one hand or of both hands to a target, or set the seven joints of an arm. |
| `set_hand_shape`, `close_hand`, `set_hand_joints`, `move_fingertip` | Choose a posture from the hand library, close it until the fingers stop, set finger joints directly or move a fingertip. |
| `note`, `recall`, `posture_sheet` | Keep a short memo, look again at earlier images, view the drawing of a posture. |
| `done`, `give_up` | Report success, or stop because the task cannot be done. |

The model's inputs are defined in the [system prompt](prompts/system.v4.md), the [posture reference sheet](prompts/postures_v3.jpg), the [tool definitions](we_harness/tools.py) and the [context rules](we_harness/context.py). Tool calls are carried out in [actions.py](we_harness/actions.py), arm paths are planned in [paths.py](we_harness/paths.py), and the hand postures are in the [posture library](we_robot/hands/library.py).

## 🧩 Tasks and scoring

The [33 benchmark tasks](tasks/README.md) come in seven categories, with photos from the physical trials, instructions and judging criteria. Human judges score each rubric step and the final outcome. The 19 core tasks are also used for the three ablations. To score your own runs, see [run files and scoring](docs/metrics.md).

The [MuJoCo keyboard demo](examples/keyboard/README.md) is separate from the 33 benchmark tasks. The simulator checks the note sequence, the final chord and the release of both keys automatically.

## 🔌 Connect a robot

Start with the [MuJoCo adapter](we_harness/backends/reference.py) and the [backend contract](docs/backend.md). The full tool set needs the joint trajectory interface, calibrated cameras, depth and segmentation. A simpler Cartesian interface leaves out synchronized arm moves and direct arm joint commands.

For hardware, supply your own drivers, hand–eye calibration, camera streams and operator controls. The [station guide](configs/hardware-example/README.md) covers measurements, corrections and projection checks. If your joint layout differs, adapt the kinematics, robot description and hand postures.

> [!WARNING]
> Review the [hardware safety checks](docs/backend.md#hardware-safety) before enabling motion. Your backend must check the entire path before execution. The controller and workcell must enforce limits and protective stops independently of the model.

Keep credentials, calibration and run files private. Runs contain images, model conversations and tool results.

## 📚 Documentation

| Guide | Covers |
|---|---|
| [Robot assets](docs/assets.md) | Mesh sources, installation, offline setup, kinematics check, optional SAM 2.1 |
| [Model settings](docs/models.md) | Presets, API clients, protocol checks, reasoning-effort presets |
| [Configure a run](docs/configuration.md) | Harness presets and ablations, motion and grasp settings, simulation |
| [Score a run](docs/metrics.md) | Simulation results, human labels, metrics and run comparisons |
| [Connect a backend](docs/backend.md) | Backend interface, hardware safety, contact feedback, coordinate conventions |
| [Set up a physical robot](configs/hardware-example/README.md) | Station files, table and depth fit, hand mounts, joint corrections |
| [Keyboard recordings](examples/keyboard/README.md) | The three recorded runs and how to reproduce them |

## 📝 Citation

If you use WEDex or this harness, please cite the report. The arXiv identifier will be added here once it is public.

```bibtex
@article{wedex2026,
  title   = {{WEDex}: Can Frontier Models Control Two Dexterous Hands in the Real World?},
  author  = {{WorldEngine Team}},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## 📄 License

WEDex Harness is released under the [MIT License](LICENSE). Files downloaded by the installer, such as the robot meshes, SAM 2.1 weights and the Wuji SDK, remain under the terms of their publishers.
