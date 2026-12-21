# Configure a run

Choose a harness preset with `--harness`. Model runs accept all four presets; the scripted player and the tool tour always use the full harness.

| Preset | Tools (joint mode) | What the model can use |
|---|---:|---|
| [Full](../configs/harness.v2.json) | 15 | 17 hand postures, depth measurements and calibrated camera views. |
| [No postures](../configs/harness.v2-no-postures.json) | 12 | Direct control of finger joints and fingertips. The posture sheet, preset shapes and posture-based closing are removed. |
| [No depth](../configs/harness.v2-no-depth.json) | 13 | RGB views, triangulation and projection onto a known plane. Depth scans and object measurement are removed. |
| [No calibration](../configs/harness.v2-no-calibration.json) | 12 | RGB views and the robot state. Both depth and the mapping from image pixels to the robot frame are removed. |

In [Cartesian mode](backend.md#cartesian-mode) each preset has two fewer tools, because the adapter leaves out `move_both` and `set_arm_joints`.

Whatever the preset, the adapter still uses its calibrated geometry for safety checks. The [hand library](../we_robot/hands/library.py) stores 524 keyframes across both hands. One further posture, `pinch_pad`, belongs to the [gripper interface](../we_robot/hands/gripper.py).

## A local experiment

Write a JSON file with only the values you want to change; everything else, including the 40-minute budget, comes from the full preset. To vary an ablation, copy its whole file or keep its `ablation` key. The optional `exclude_tools` list removes named tools from the selected set. The ablation presets also adjust the prompt and the observations.

```sh
mkdir -p local
printf '%s\n' '{"context":{"memo_max_chars":1200},"budget":{"max_minutes":15}}' > local/short.json
uv run --locked python -m we_harness sim --harness local/short.json --out outputs/short
```

From Python, pass the same path to `build_episode` as `config=`. The run's provenance records the merged settings. The output limit, effort and request timeout come from the [model preset](models.md). The limits of six calls and one motion per decision, and the tool argument schemas, are fixed by the protocol.

## What to edit

| File or section | What it sets |
|---|---|
| `budget` | Minutes, an optional decision limit, attempts per request, consecutive invalid decisions and the total time allowed for failed API requests (10 minutes by default). |
| `context` | Decisions per segment, allowed continuation restarts and memo length. A new segment carries over the written log and the memo. |
| `actions` | Motion subdivision, stopping, grasping and feedback. See the groups below. |
| `system_prompt`, `reference_sheet` | Paths, either relative to the repository root or absolute. Keep the template fields when you edit the prompt. |
| [Simulation](../configs/simulation.json) | Table height, workspace, camera resolution, field of view, optical offset, joint and wrist limits, and planning settings. Select a file with `--scene-config`. |
| [Reset](../configs/reset.json) | Seven angles per arm in degrees and a fixed hand shape. Select a file with `--reset-config`. This sets only the simulated start pose and never commands hardware. |
| [Physical setup](../configs/hardware-example/README.md) | The measured geometry and approved operating limits that the adapter reads. Each installation needs its own values. |

### Motion and contact

Names ending in `_m` are in meters, `_mm` in millimeters and `_deg` in degrees. Ratios and shares are fractions. The built-in prompt and tool descriptions use the same action settings as the executor. Check `system_prompt.txt` and `tools.json` in a run directory to see what the model received.

- **Arm paths.** `trajectory` chooses between continuous joint paths and individual steps. `step_m`, `step_deg` and `max_steps` control subdivision, and `stage_lifts_m` lists fallback lift heights. `max_off_line_m` and `max_waypoint_deg` limit the deviation from the line and the change between waypoints.
- **Approach.** `until_blocked_ratio` compares the observed travel with the requested increment. For a joint probe, `press_mm` in the [`move_palm` call](backend.md#approach-until-blocked) requests a hold target past the contact; by default the arm keeps its last command. `stall_mm`, `limit_classify_deg` and `arrive_tolerance_mm` help tell lag, a joint limit and arrival apart.
- **Hand changes.** Disable `shape_on_the_way` to request posture changes separately from arm motion. With `keep_reference` enabled, the wrist may move during a posture change to keep the reference point in place. `shape_step_deg` and `direct_step_deg` set the step sizes. Leave both shape floors at null to use the station limits. If the planner finds no route without finger contact, the precheck warns by default and rejects the change when `refuse_finger_contact` is enabled. The controller enforces its own limits throughout.
- **Grasps.** `close_steps`, `close_step_mm`, `max_close_steps`, `power_preshape_mm`, `aperture_unit` and `max_squeeze_mm` control opening, closing and squeezing. The contact, stall, plateau, direct-stop and hook settings interpret the feedback and set the hold command. Each field is documented next to its definition in [ActionConfig](../we_harness/actions.py).

For example, `contact_confirm_steps` sets the number of consecutive steps used to confirm a finger stop. Arm probes use a separate two-step check with `until_blocked_ratio`. The grip thresholds are `stall_ratio`, `contact_lag_deg` and `contact_follow_share`. For hooks, `thumb_stage_step` sets the nominal thumb increment and `hook_hold_lead_deg` limits how far the command leads the measured joints before extra squeeze.

### Joint planning

The `arms.planning` object in the scene file and in the physical robot template sets the IK gains, the rest angles and their weights, and the largest joint-angle change per path segment. The rest angles bias the redundant joints during planning and are separate from the starting pose. The [reference adapter](../we_harness/backends/joints.py) reads these settings directly; a physical adapter must map them to its own planner and enforce its own limits.

The physical template sets `step_mode` to `joint`, which supports all 15 tools. For a Cartesian-only integration, copy [backend-tcp.json](../configs/backend-tcp.json) as your private `backend.json`; this mode leaves out `move_both` and `set_arm_joints`. Read the [interface contract](backend.md) before using either mode.

## Simulation

Install the [robot assets](assets.md) first. MuJoCo supplies the camera calibration, and each episode starts at the [reset pose](../configs/reset.json) with both hands open. On headless Linux the CLI selects EGL. To change the scene, edit a copy of [simulation.json](../configs/simulation.json):

```sh
mkdir -p local
cp configs/simulation.json local/scene.json
uv run --locked python -m we_harness sim --scene-config local/scene.json --out outputs/custom
```

- `table_z_m` moves the table, the objects and the scripted approach heights together. The robot base, workspace and reset pose stay where they are.
- For each camera, set the image resolution, the vertical field of view and the optical offset along the mount's local X axis, in meters. The simulator computes the intrinsics and moves the wrist views with the hands.
- By default, segmentation uses rendered masks. To run SAM 2.1 on the RGB frames, [install the weights and worker](assets.md#optional-segmentation) and add `--segmentation sam2`.
- A nonnegative `--seed` changes the notes and the keyboard position. With `--model`, if both `--max-decisions` and the configured decision limit are set, the smaller one applies.
- `--tool-tour` requires `--model`. The scripted player and the tool tour use the full harness.

### Verify the installation

The quick check runs offline, and the full check adds rendered views and the episode loop. The assembly check compares 2,620 fingertip positions against MuJoCo. The two test runs cover the schematic robot and the assembled robot.

```sh
uv run --locked python -m we_harness.preflight
uv run --locked python -m we_harness.preflight --mode full
(
  unset WEDEX_URDF
  uv run --locked --extra test python -m pytest -q
)
(
  # For headless Linux, uncomment the next line.
  # export MUJOCO_GL=egl
  export WEDEX_URDF="$PWD/assets/local/robot.urdf"
  uv run --locked python -m scripts.check_reference
  uv run --locked --extra test python -m pytest -q
)
```
