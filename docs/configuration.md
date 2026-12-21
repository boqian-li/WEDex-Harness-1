# Configure a run

Select a harness preset with `--harness`. Model runs accept all four presets. Scripted runs and the tool tour always use the full harness.

| Preset | Tools in joint mode | What the model can use |
|---|---:|---|
| [Full](../configs/harness.v2.json) | 15 | 17 hand postures, depth measurements and calibrated camera views. |
| [No postures](../configs/harness.v2-no-postures.json) | 12 | Direct finger joint and fingertip control. The posture sheet, preset shapes and posture-based closure are removed. |
| [No depth](../configs/harness.v2-no-depth.json) | 13 | RGB views, triangulation and projection onto a known plane. Depth scans and object measurements are removed. |
| [No calibration](../configs/harness.v2-no-calibration.json) | 12 | RGB views and robot state. The model loses both depth and the mapping from image pixels to the robot frame. |

In [Cartesian mode](backend.md#cartesian-mode), subtract two tools from each count. The adapter omits `move_both` and `set_arm_joints`.

The backend still uses its calibrated geometry for safety checks in every condition. The [hand library](../we_robot/hands/library.py) stores 524 keyframes across both hands. One additional posture, `pinch_pad`, belongs to the gripper adapter.

## A local experiment

Create a JSON file with only the values you want to change. Missing entries inherit the full preset, including the 40-minute budget. For a variant of an ablation, copy its whole file or keep its `ablation` key. The optional `exclude_tools` list removes named tools from the selected set. The ablation presets also adjust the prompt and observations.

```sh
mkdir -p local
printf '%s\n' '{"context":{"memo_max_chars":1200},"budget":{"max_minutes":15}}' > local/short.json
uv run --locked python -m we_harness sim --harness local/short.json --out outputs/short
```

From Python, pass the same path as `config=` to `build_episode`. The saved provenance records the merged settings. A model's output limit, effort and request timeout come from its [model preset](models.md). The six calls per turn, one physical motion per turn, and tool argument schemas are part of the protocol.

## What to edit

| File or section | What changes |
|---|---|
| `budget` | Minutes, optional decision limit, attempts per decision, consecutive invalid decisions and cumulative API failure time. Failed request time has its own 10-minute allowance. |
| `context` | Decisions per segment, allowed continuation restarts and memo length. A fresh segment carries the written log and memo. |
| `actions` | Motion subdivision, stopping, grasping and feedback. See the groups below. |
| `system_prompt`, `reference_sheet` | Paths relative to the repository root or absolute paths. Keep the template fields when editing the prompt. |
| [Simulation](../configs/simulation.json) | Table height, workspace, camera resolution, field of view, optical offset, joint and wrist limits, and planning settings. Select with `--scene-config`. |
| [Reset](../configs/reset.json) | Seven angles per arm in degrees and a fixed hand shape. Select with `--reset-config`. Changing a simulated pose never commands hardware. |
| [Physical setup](../configs/hardware-example/README.md) | The adapter reads the measured geometry and approved operating limits. Each installation needs its own values. |

### Motion and contact

Distances ending in `_m` use metres. Suffixes `_mm` and `_deg` mean millimetres and degrees. Ratios and shares are fractions.

- **Arm paths.** `trajectory` selects continuous joint paths or individual steps. `step_m`, `step_deg` and `max_steps` control subdivision. `stage_lifts_m` lists fallback lift heights. `max_off_line_m` and `max_waypoint_deg` bound deviations and waypoint changes.
- **Approach.** `until_blocked_ratio` compares observed travel with the requested increment. For a joint probe, set `press_mm` in the [move_palm call](backend.md#approach-until-blocked) to request a hold target past contact. By default the arm keeps its last command. `stall_mm`, `limit_classify_deg` and `arrive_tolerance_mm` help distinguish lag, a joint limit and arrival.
- **Hand changes.** `shape_on_the_way`, `keep_reference`, `shape_step_deg` and `direct_step_deg` control coordination and increments. Leave both shape floors null to inherit the station limits. `refuse_finger_contact` selects how the harness handles predicted finger contact. The controller independently enforces its limits.
- **Grasps.** `close_steps`, `close_step_mm`, `max_close_steps`, `power_preshape_mm`, `aperture_unit` and `max_squeeze_mm` control opening, closure and squeeze. The contact, stall, plateau, direct-stop and hook settings interpret feedback and set the hold command. [ActionConfig](../we_harness/actions.py) documents each field next to its definition.

### Joint planning

The `arms.planning` object in the scene and physical robot templates sets the IK gains, rest angles, rest weights and maximum joint path segment. The rest angles bias redundant joints during planning. The initial pose is separate. The [reference adapter](../we_harness/backends/joints.py) reads these settings directly. A physical adapter must map them to its planner and enforce its own limits.

The physical template sets `step_mode` to `joint`, which supports all 15 tools. For a Cartesian-only integration, copy [backend-tcp.json](../configs/backend-tcp.json) as your private `backend.json`. This mode omits `move_both` and `set_arm_joints`. See the [interface contract](backend.md) before using either mode.

## Simulation

Install the [robot assets](assets.md) first. MuJoCo supplies the camera calibration and starts at the [reset pose](../configs/reset.json) with both hands open. The CLI selects EGL on headless Linux. To change the scene, copy [simulation.json](../configs/simulation.json) and edit your copy.

```sh
mkdir -p local
cp configs/simulation.json local/scene.json
uv run --locked python -m we_harness sim --scene-config local/scene.json --out outputs/custom
```

- `table_z_m` moves the table, objects and scripted approach heights together. The robot base, workspace and reset pose stay fixed.
- For each camera, set the image resolution, vertical field of view and optical offset along the mount’s local X axis in metres. The simulator computes intrinsics and updates the wrist views as the hands move.
- The default segmentation uses rendered masks. To run SAM 2.1 on RGB frames, [install the weights and worker](assets.md#optional-segmentation), then add `--segmentation sam2`.
- Use a nonnegative `--seed` to vary the notes and keyboard position. With `--model`, the smaller of `--max-decisions` and the configured turn limit applies when both are set.
- `--tool-tour` requires `--model`. Scripted runs and the guided tour use the full harness.

### Verify the installation

The quick check runs offline. The full check adds rendered views and the episode loop. The assembly check compares 2,620 fingertip positions against MuJoCo. The two test runs cover the schematic and assembled robots.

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
