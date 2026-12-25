<div align="center">

<a href="https://worldengine.ai/wedex/"><img src="docs/media/banner.webp" width="100%" alt="WEDex Harness, the harness behind WEDex. Frontier models control two five-fingered hands, on a real robot or in MuJoCo. 7 frontier models, 33 real-world tasks, 4,305 human-judged trials."></a>

[Leaderboard](https://worldengine.ai/wedex/) · [Blog](https://worldengine.ai/wedex/analysis/) · [Technical report](https://arxiv.org/abs/2612.40532) · [Tasks](tasks/README.md) · [Documentation](#documentation) · [Contact](#contact)

[![Leaderboard](https://img.shields.io/badge/Leaderboard-worldengine.ai%2Fwedex-1A5FB4)](https://worldengine.ai/wedex/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.40532-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.40532)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![MuJoCo](https://img.shields.io/badge/Simulation-MuJoCo-2E7D6B)](#1-run-the-keyboard-demo)
[![License: MIT](https://img.shields.io/badge/License-MIT-6A655D)](LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/worldEngineDev/WEDex-Harness/tests.yml?branch=main&label=Tests)](https://github.com/worldEngineDev/WEDex-Harness/actions/workflows/tests.yml)

<a href="https://worldengine.ai/wedex/analysis/#demo"><img src="docs/media/demo.gif" width="100%" alt="Scenes from the short film on the real robot: unscrewing a light bulb, dropping coins into a bank, serving bread with tongs, clicking a pen one-handed, folding a towel, tying a knot and writing Hi on a whiteboard"></a>

Clips from our short film <i>Who Am I?</i> · <a href="https://worldengine.ai/wedex/analysis/#demo">Watch the full film</a>

</div>

This is the harness behind [WEDex](https://worldengine.ai/wedex/), in which seven frontier models attempted [33 tasks](tasks/README.md) on a real robot, from putting fruit into a bowl to tying a knot. At each decision the model sees three camera images and a state report, and replies with tool calls that locate points, move the arms and shape the hands. You can run the harness in MuJoCo, try it with your own model and connect it to your own robot.

## <img src="docs/media/fluent/sparkles.svg" width="30" height="24" alt="">Highlights

- <img src="docs/media/fluent/robot.svg" width="20" height="20" alt=""> **Tested on a real robot.** Seven frontier models attempted 33 everyday tasks with two arms and two five-fingered hands, in 4,305 trials, each scored step by step by a human judge.
- <img src="docs/media/fluent/brain.svg" width="20" height="20" alt=""> **One harness for every model.** GPT, Claude and Gemini models get the same system prompt, tools and observations, and are called through their APIs, with no coding agent in between.
- <img src="docs/media/fluent/raised-hand.svg" width="20" height="20" alt=""> **Tools, not skills.** The 15 tools work at the level of hand targets, postures and joint angles. There are no built-in skills and no code execution, so the model chooses every motion, and the harness checks each one before it runs.
- <img src="docs/media/fluent/hammer-and-wrench.svg" width="20" height="20" alt=""> **Start without a robot.** The keyboard demo runs in MuJoCo with no robot and no API key. To use hardware, connect your controller through a Python adapter.

## <img src="docs/media/fluent/trophy.svg" width="30" height="24" alt="">Results

<a href="https://worldengine.ai/wedex/"><img src="docs/media/results.png" width="100%" alt="Results with the full harness. Success rate, step completion, tasks solved at least once and in all ten trials: GPT-6.3 Astra 45.2%, 61.5%, 22, 5; GPT-6.2 Astra 35.5%, 49.9%, 21, 3; GPT-6.2 Sol 20.3%, 39.5%, 14, 1; Claude Fable 5.2 17.9%, 32.9%, 12, 2; Gemini 4 Neon 15.5%, 33.5%, 11, 1; Claude Opus 5.5 9.1%, 20.6%, 9, 1; Gemini 4 Carbon 4.8%, 18.3%, 3, 1."></a>

Each model ran 10 trials of every task on the real robot, with the full harness and high reasoning effort. Step completion is the share of rubric steps completed, and a task counts as solved if at least one of its trials succeeds. The [leaderboard](https://worldengine.ai/wedex/) adds confidence intervals, costs, the ablations and trial videos.

<details>
<summary>Results as a table</summary>

| Model | Success rate | Step completion | Tasks solved | All 10 trials |
|---|---:|---:|---:|---:|
| GPT-6.3 Astra | **45.2%** | **61.5%** | **22** / 33 | **5** |
| GPT-6.2 Astra | 35.5% | 49.9% | 21 / 33 | 3 |
| GPT-6.2 Sol | 20.3% | 39.5% | 14 / 33 | 1 |
| Claude Fable 5.2 | 17.9% | 32.9% | 12 / 33 | 2 |
| Gemini 4 Neon | 15.5% | 33.5% | 11 / 33 | 1 |
| Claude Opus 5.5 | 9.1% | 20.6% | 9 / 33 | 1 |
| Gemini 4 Carbon | 4.8% | 18.3% | 3 / 33 | 1 |

</details>

## <img src="docs/media/fluent/rocket.svg" width="30" height="24" alt="">Quick start

### 1. Run the keyboard demo

The demo runs locally and needs no robot or API key. A scripted player reads four colored lights, plays the melody from memory, then presses the two outer keys together and lifts both fingers ([watch it](examples/keyboard/script.mp4)).

You need [uv](https://docs.astral.sh/uv/), Python 3.11 or later and OpenGL (EGL on headless Linux). Recording video also needs FFmpeg with libx264 and AAC.

From the repository root, install the Python dependencies, download and assemble the robot model, and run the demo:

```sh
uv sync --locked
uv run --locked python scripts/download_assets.py
uv run --locked python -m we_harness sim --video --out outputs/keys
```

The video is `outputs/keys/keyboard.mp4`, and `outputs/keys/simulation.json` shows `"ok": true` when the run succeeds. Without FFmpeg, leave out `--video`. For a different melody, add `--seed 17` and use a new output directory.

### 2. Run with your own model

Next, let a model choose the moves. Watch [GPT-6.3 Astra play the keyboard](examples/keyboard/astra63-free.mp4), or a [guided run](examples/keyboard/astra63-tour.mp4) in which it uses more of the tools. The [three-camera replay](examples/keyboard/views.mp4) pairs each observation from the guided run with the calls the model made next.

The Bash example below asks for your OpenAI API key without echoing it, checks that GPT-6.3 Astra handles the tool protocol, and starts free play if the check passes. Both steps make paid requests. For Claude or Gemini, see [model setup](docs/models.md#choose-a-client).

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

The video is `outputs/free/keyboard.mp4`. In `outputs/free/simulation.json`, `task_success` tells you whether the model played the sequence correctly and released the keys, and `outcome` tells you how the run ended; `model_done` means the model declared the task done.

A run has 40 minutes by default. Add `--max-decisions 20` to stop after 20 decisions, or `--tool-tour` to ask the model to demonstrate specific tools. Use a new output directory for each run.

### 3. Connect your robot

To run on hardware, write a Python adapter for your controller and supply the drivers, camera streams, hand–eye calibration and operator controls. The full set of 15 tools also needs joint trajectories, calibrated depth and segmentation.

1. [Choose an interface](docs/backend.md#integration-order) and [set up your station](configs/hardware-example/README.md).
2. [Check the camera views](docs/backend.md#check-the-views) with motion disabled.
3. [Run the full protocol check](docs/models.md#full-protocol-check) with the model and harness preset you plan to use.
4. [Run a task from your controller](docs/backend.md#wire-a-trial-in-python) and review the saved frames.

> [!WARNING]
> Before enabling motion, verify the [hardware safeguards](docs/backend.md#hardware-safety). Your controller must enforce its own limits and protective stops, independently of the harness. Keep an operator at the emergency stop during every physical trial.

## <img src="docs/media/fluent/gear.svg" width="30" height="24" alt="">How it works

<img src="docs/media/how-it-works.webp" width="100%" alt="One decision. See: the model receives three RGB images (head and both wrists) and a text state report. The harness uses depth from the head camera for 3D measurements. Decide: the model replies with one to six tool calls, at most one of them a motion, for example move_palm for the right hand. Guard: the harness checks for collisions, joint limits, reach and workspace limits. It blocks motions that violate safety limits. Act: the harness runs the calls in order and reports what it measured. The robot has two 7-joint arms, five-fingered hands with 20 joints each, a head camera with depth and a camera on each wrist, and also runs in MuJoCo.">

*A real decision: GPT-6.3 Astra lowers the bread toward the plate while serving bread with tongs. The images, reply and report come from the trial, with cuts marked [...].*

The harness validates the calls before it runs any of them, then runs them in order and reports what happened. In one decision, for example, the model can locate a key, save the melody to its memo and move a fingertip to the key; the harness then reports where the finger actually stopped. See [how the harness works](docs/harness.md) for the full decision loop.

### The 15 tools

| Tools | What they do |
|---|---|
| `scan_scene`, `locate`, `measure_object` | Find objects, turn image points into 3D points and measure objects or their parts. |
| `move_palm`, `move_both`, `set_arm_joints` | Move one or both hands to a target, or set an arm's joint angles. |
| `set_hand_shape`, `close_hand`, `set_hand_joints`, `move_fingertip` | Choose a [hand posture](prompts/postures_v3.jpg), close the hand, set finger joints or move a fingertip. |
| `note`, `recall`, `posture_sheet` | Save a memo, bring back an earlier image or view a posture drawing. |
| `done`, `give_up` | Declare the task done, or stop and explain why it cannot be completed. |

### Hand posture library

<img src="docs/media/postures.webp" width="100%" alt="The 18 hand postures of the posture library, closing and opening together. Open, Flat and Point are fixed. Side pinch, Pad pinch, Tip pinch, Lateral (key) grip, Tripod, Tip tripod, Quadpod, Tip quadpod and Palmar clamp take an opening in millimetres. Power, Spherical and Rim take a diameter in millimetres. Hook, Index hook and Two-finger hook take a closure.">

`set_hand_shape` puts a hand in one of 18 preset postures and sets the posture's parameter: the opening in millimetres for the nine pinches and clamps, the object's diameter for the power, spherical and rim grasps, or the closure of a hook. Open, flat and point have no parameter. `close_hand` closes the hand along the same posture. At the start the model sees a [reference sheet](prompts/postures_v3.jpg) with every posture, and `posture_sheet` shows one posture in detail.

### Harness ablations

The **full harness** gives the model preset hand postures, depth and calibrated camera views. The three ablations remove some of these capabilities, and all three were run on the 19 core tasks.

- **No postures** removes the preset hand postures. The model controls the finger joints and fingertips directly.
- **No depth** removes depth but keeps all three RGB views and the camera calibration, so the model can still triangulate 3D points.
- **No calibration** removes both depth and the mapping from image pixels to robot coordinates.

The full harness is the default. To run an ablation, add its [preset](docs/configuration.md) to a model run, for example `--harness configs/harness.v2-no-depth.json`. The scripted player and the tool tour always use the full harness.

## <img src="docs/media/fluent/brain.svg" width="30" height="24" alt="">Supported models

| Provider | Models in the benchmark | Clients |
|---|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/logos/openai-dark.svg"><img src="docs/media/logos/openai.svg" width="18" height="18" alt=""></picture>&nbsp; OpenAI | GPT-6.3 Astra, GPT-6.2 Astra, GPT-6.2 Sol | OpenAI Responses |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/logos/anthropic-dark.svg"><img src="docs/media/logos/anthropic.svg" width="18" height="18" alt=""></picture>&nbsp; Anthropic | Claude Fable 5.2, Claude Opus 5.5 | Anthropic Messages |
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/logos/gemini-dark.svg"><img src="docs/media/logos/gemini.svg" width="18" height="18" alt=""></picture>&nbsp; Google | Gemini 4 Neon, Gemini 4 Carbon | Gemini API |

See [model settings](docs/models.md) for the presets, request limits, credentials and protocol checks.

## <img src="docs/media/fluent/puzzle-piece.svg" width="30" height="24" alt="">Tasks and scoring

<a href="tasks/README.md"><img src="docs/media/tasks.webp" width="100%" alt="The starting scenes of the 33 tasks, grouped into seven categories: basic manipulation, precise placement, tool use, in-hand manipulation, bimanual coordination, perception and reasoning, and long-horizon tasks. A star marks the 19 core tasks."></a>

Each of the [33 tasks](tasks/README.md) has a photo of its starting scene, the instruction given to the model and a rubric of steps. ★ marks the 19 core tasks used in the [ablations](#harness-ablations). The keyboard demo is a separate simulated task that is scored automatically.

After a physical trial, review the saved frames, mark each rubric step and the final outcome in `label.json`, then [update the metrics and compare runs](docs/metrics.md#review-a-physical-run). Run directories contain images, prompts and model replies, so keep them private.

## <img src="docs/media/fluent/books.svg" width="30" height="24" alt="">Documentation

| Guide | Contents |
|---|---|
| [How the harness works](docs/harness.md) | The decision loop, memory, time limits and outcomes |
| [Model settings](docs/models.md) | Model presets, API clients, protocol checks and reasoning-effort presets |
| [Configure a run](docs/configuration.md) | Harness presets, motion settings and installation checks |
| [Score a run](docs/metrics.md) | Simulation results, human labels, metrics and run comparisons |
| [Robot assets](docs/assets.md) | Mesh sources, installation and optional SAM 2.1 segmentation |
| [Connect your robot](docs/backend.md) | The adapter interface, hardware safety, contact feedback and coordinate conventions |
| [Set up a physical robot](configs/hardware-example/README.md) | Station files, table and depth fitting, hand mounts and joint corrections |
| [Keyboard recordings](examples/keyboard/README.md) | The three recorded runs and how to reproduce them |

## <img src="docs/media/fluent/speech-balloon.svg" width="30" height="24" alt="">Contact

[Boqian Li](https://boqian-li.github.io/) leads [WEDex](https://worldengine.ai/wedex/), from the benchmark design and the real-robot experiments to this harness, the [technical report](https://arxiv.org/abs/2612.40532) and the [blog](https://worldengine.ai/wedex/analysis/). For questions about the harness or the benchmark, email [boqian.li@worldengine.ai](mailto:boqian.li@worldengine.ai) or [boqianlihuster@gmail.com](mailto:boqianlihuster@gmail.com). Please report bugs and setup problems in [GitHub Issues](https://github.com/worldEngineDev/WEDex-Harness/issues).

**Business and model evaluation.** For business collaborations with WorldEngine, or to have your model evaluated on the WEDex tasks, email [contact@worldengine.ai](mailto:contact@worldengine.ai).

## <img src="docs/media/fluent/memo.svg" width="30" height="24" alt="">Citation

If you use WEDex or this harness, please cite the [technical report](https://arxiv.org/abs/2612.40532):

```bibtex
@article{wedex2026,
  title         = {{WEDex}: Can Frontier Models Control Two Dexterous Hands in the Real World?},
  author        = {{WorldEngine AI Inc.} and Boqian Li and Changhao Song and Jieyu Zhao and Haonan Chang and Jiawei Yang and Di Huang and Yue Wang},
  journal       = {arXiv preprint arXiv:2612.40532},
  year          = {2026},
  eprint        = {2612.40532},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.40532}
}
```

## <img src="docs/media/fluent/scroll.svg" width="30" height="24" alt="">License

WEDex Harness is released under the [MIT License](LICENSE). Files downloaded by the installer, such as the robot meshes, the SAM 2.1 weights and the Wuji SDK, remain under their publishers' terms.
