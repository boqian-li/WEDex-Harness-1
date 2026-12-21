<div align="center">

# WEDex Harness

**An agent harness that lets frontier models control a bimanual robot with five-fingered hands, in MuJoCo or on real hardware.**

[![Blog](https://img.shields.io/badge/Blog-worldengine.ai%2Fwedex-1A5FB4)](https://worldengine.ai/wedex/)
[![arXiv](https://img.shields.io/badge/arXiv-coming_soon-B31B1B?logo=arxiv&logoColor=white)](#-citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-6A655D)](LICENSE)

<a href="https://worldengine.ai/wedex/"><img src="docs/media/demo.gif" width="100%" alt="Scenes from the short film on the real robot: unscrewing a light bulb, dropping coins into a bank, serving bread with tongs, clicking a pen one-handed, folding a towel, tying a knot and writing Hi on a whiteboard"></a>

Clips from our short film <i>Who Am I?</i> · <a href="https://worldengine.ai/wedex/">Watch the full film</a>

</div>

This is the harness behind [WEDex](https://worldengine.ai/wedex/), in which seven frontier models attempted [33 tasks](tasks/README.md) on a real robot, from putting fruit into a bowl to tying a knot. At each decision the model sees three camera images and a state report, and replies with tool calls that locate points, move the arms and shape the hands. You can run the harness in MuJoCo, try it with your own model and connect it to your own robot.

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

Each model ran 10 trials of every task on the real robot, with the full harness and high reasoning effort. Step completion is the share of rubric steps completed, and a task counts as solved if at least one of its trials succeeds. The [blog](https://worldengine.ai/wedex/) has the full results, the ablations and trial videos.

## 🚀 Quick start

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

## 🧠 How it works

Each decision starts with the robot state, images from the head camera and both wrist cameras, and the results of the previous decision. The model replies with up to six tool calls, of which at most one may move the robot. The harness validates the calls, runs them in order and reports what happened.

In one decision, for example, the model can locate a key, save the melody to its memo and move a fingertip to the key; the harness then reports where the finger actually stopped. See [how the harness works](docs/harness.md) for the full decision loop.

### The 15 tools

| Tools | What they do |
|---|---|
| `scan_scene`, `locate`, `measure_object` | Find objects, turn image points into 3D points and measure objects or their parts. |
| `move_palm`, `move_both`, `set_arm_joints` | Move one or both hands to a target, or set an arm's joint angles. |
| `set_hand_shape`, `close_hand`, `set_hand_joints`, `move_fingertip` | Choose a [hand posture](prompts/postures_v3.jpg), close the hand, set finger joints or move a fingertip. |
| `note`, `recall`, `posture_sheet` | Save a memo, bring back an earlier image or view a posture drawing. |
| `done`, `give_up` | Declare the task done, or stop and explain why it cannot be completed. |

### Harness ablations

The **full harness** gives the model preset hand postures, depth and calibrated camera views. The three ablations remove some of these capabilities, and all three were run on the 19 core tasks.

- **No postures** removes the preset hand postures. The model controls the finger joints and fingertips directly.
- **No depth** removes depth but keeps all three RGB views and the camera calibration, so the model can still triangulate 3D points.
- **No calibration** removes both depth and the mapping from image pixels to robot coordinates.

The full harness is the default. To run an ablation, add its [preset](docs/configuration.md) to a model run, for example `--harness configs/harness.v2-no-depth.json`. The scripted player and the tool tour always use the full harness.

## 🧩 Tasks and scoring

Each of the [33 tasks](tasks/README.md) has a photo of its starting scene, the instruction given to the model and a rubric of steps. ★ marks the 19 core tasks used in the [ablations](#harness-ablations). The keyboard demo is a separate simulated task that is scored automatically.

After a physical trial, review the saved frames, mark each rubric step and the final outcome in `label.json`, then [update the metrics and compare runs](docs/metrics.md#review-a-physical-run). Run directories contain images, prompts and model replies, so keep them private.

## 📚 Documentation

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

## 📝 Citation

If you use WEDex or this harness, please cite:

```bibtex
@misc{wedex2026,
  title   = {{WEDex}: Can Frontier Models Control Two Dexterous Hands in the Real World?},
  author  = {{WorldEngine Team}},
  url     = {https://worldengine.ai/wedex/},
  year    = {2026}
}
```

We will replace this entry with the arXiv reference once the paper is public.

## 📄 License

WEDex Harness is released under the [MIT License](LICENSE). Files downloaded by the installer, such as the robot meshes, the SAM 2.1 weights and the Wuji SDK, remain under their publishers' terms.
