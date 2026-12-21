<div align="center">

# WEDex Harness

**A shared harness for testing how language models use two arms and ten fingers.**

[![Blog](https://img.shields.io/badge/Blog-worldengine.ai%2Fwedex-1A5FB4)](https://worldengine.ai/wedex/)
[![arXiv](https://img.shields.io/badge/arXiv-coming_soon-B31B1B?logo=arxiv&logoColor=white)](#-citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-6A655D)](LICENSE)

<a href="https://worldengine.ai/wedex/"><img src="docs/media/demo.gif" width="100%" alt="Scenes from the short film on the real robot: unscrewing a light bulb, dropping coins into a bank, serving bread with tongs, clicking a pen one-handed, folding a towel, tying a knot and writing Hi on a whiteboard"></a>

Clips from <i>Who Am I?</i> · <a href="https://worldengine.ai/wedex/">Watch the short film</a>

</div>

Seven models tackled [33 tasks](tasks/README.md) on a real robot, from putting fruit in a bowl to tying a knot. Try the same harness in MuJoCo, then connect it to your own robot.

**[1. Run the demo](#1-run-the-keyboard-demo)** · **[2. Use your API key](#2-run-with-your-own-model)** · **[3. Connect your robot](#3-connect-your-robot)** · [Documentation](#-documentation)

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

Each turn starts with the robot’s state, images from the head and both wrists, and the previous turn’s results. The model can make up to six tool calls. Only one call can move the robot.

For example, the model can locate a key, save the melody and move a fingertip toward the key in one turn. The harness checks the calls, runs them in order and reports where the finger stopped. [See the decision loop in detail](docs/harness.md).

### The 15 tools

| Tools | What they do |
|---|---|
| `scan_scene`, `locate`, `measure_object` | Find objects, turn image coordinates into 3D points and measure objects or their parts. |
| `move_palm`, `move_both`, `set_arm_joints` | Move one or both hands to a target or set an arm’s joint angles. |
| `set_hand_shape`, `close_hand`, `set_hand_joints`, `move_fingertip` | Choose a [hand posture](prompts/postures_v3.jpg), close the hand, set finger joints or move a fingertip. |
| `note`, `recall`, `posture_sheet` | Save a memo, retrieve earlier images or view a posture drawing. |
| `done`, `give_up` | Claim success or explain why the task cannot be completed. |

### Harness ablations

The **full harness** gives the model preset hand shapes, depth and calibrated camera views. We tested three variations on 19 core tasks.

- **No postures** removes preset hand shapes. The model controls fingers directly.
- **No depth** keeps all three RGB views and camera calibration. The model can still triangulate 3D points.
- **No calibration** removes both depth and the mapping from image pixels to robot coordinates.

The full harness is the default. To [switch presets](docs/configuration.md), add an option such as `--harness configs/harness.v2-no-depth.json` to the model’s simulation command. The script and guided tour always use the full harness.

## 1. Run the keyboard demo

The demo runs locally without a robot or API key. [Watch the scripted run](examples/keyboard/script.mp4) to see how the robot reads four colored lights, plays the melody from memory, then presses the two outer keys together and lifts both fingers.

You’ll need [uv](https://docs.astral.sh/uv/), Python 3.11 or later and an OpenGL runtime (EGL on headless Linux). For video, install FFmpeg with libx264 and AAC.

Run these commands from the repository root. They install the Python dependencies, download and assemble the robot model, then run the demo.

```sh
uv sync --locked
uv run --locked python scripts/download_assets.py
uv run --locked python -m we_harness sim --video --out outputs/keys
```

Watch `outputs/keys/keyboard.mp4` and check for `"ok": true` in `outputs/keys/simulation.json`. To run without FFmpeg, omit `--video`. For a different melody, add `--seed 17` and choose a new output directory.

## 2. Run with your own model

After step 1, let a model choose its own moves. Watch [Astra 6.3 play the keyboard](examples/keyboard/astra63-free.mp4) or see how it uses more tools in a [guided run](examples/keyboard/astra63-tour.mp4). The [three-camera replay](examples/keyboard/views.mp4) pairs each observation from the guided run with the calls the model made next.

This Bash example prompts for your OpenAI API key without displaying it. It checks GPT-6.3 Astra’s tool use and starts free play if the check passes. Both steps use paid requests. For Claude or Gemini, see [model setup](docs/models.md#choose-a-client).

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

Watch `outputs/free/keyboard.mp4`. In `outputs/free/simulation.json`, `task_success` tells you whether the model played the sequence correctly and released the keys. The `outcome` field tells you how the run ended. For example, `model_done` means the model claimed success.

The default budget is 40 minutes. Add `--max-decisions 20` to limit the run to 20 turns or `--tool-tour` to ask the model to demonstrate specific tools. Choose a fresh output directory for each run.

## 3. Connect your robot

Write a Python adapter for your controller and supply the drivers, camera streams, hand–eye calibration and operator controls. The full set of 15 tools uses joint trajectories, calibrated depth and segmentation.

1. [Choose an interface](docs/backend.md#integration-order) and [configure your station](configs/hardware-example/README.md).
2. [Check the camera views](docs/backend.md#check-the-views) with motion disabled.
3. [Check the model protocol](docs/models.md#full-protocol-check) with the same model and harness preset.
4. [Run a task from your controller](docs/backend.md#wire-a-trial-in-python) and review the saved frames.

> [!WARNING]
> Before enabling motion, verify the [hardware safeguards](docs/backend.md#hardware-safety). Your controller must enforce limits and protective stops independently. Keep an operator at the emergency stop during physical trials.

## 🧩 Tasks and scoring

The [33 physical tasks](tasks/README.md) include a starting photo, an instruction and a scoring rubric. Stars mark the 19 tasks used for [ablations](#harness-ablations). The keyboard is a separate simulation demo with automatic scoring.

For a physical trial, review the saved frames, mark each step and judge the final outcome in `label.json`. Then [refresh the metrics and compare runs](docs/metrics.md#review-a-physical-run). Keep run directories private. They contain images, prompts and model replies.

## 📚 Documentation

| Guide | Covers |
|---|---|
| [How the harness works](docs/harness.md) | Decision loop, memory, time limits and outcomes |
| [Robot assets](docs/assets.md) | Mesh sources, installation and optional SAM 2.1 |
| [Model settings](docs/models.md) | Presets, API clients, protocol checks, reasoning-effort presets |
| [Configure a run](docs/configuration.md) | Presets, motion settings and installation checks |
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
