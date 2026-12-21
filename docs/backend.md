# Connect your robot

When the model requests a tool, the harness plans the motion and calls your Python adapter, which sends commands to the controller and returns measured feedback. The [MuJoCo adapter](../we_harness/backends/reference.py) and its [joint controller](../we_harness/backends/joints.py) are complete working examples.

## Integration order

1. **Choose an interface.** Compare your arms, hands and cameras with the [reference robot](assets.md#robot-geometry), and pick one of the two interfaces below.
2. **Prepare the station.** Supply the hand–eye calibration and follow the [station guide](../configs/hardware-example/README.md), which turns recorded measurements into a fitted URDF, camera transforms and limits.
3. **Implement the adapter.** Start from the [adapter reference](#adapter-reference), connect your drivers and apply the [fitted geometry](../configs/hardware-example/README.md#6-use-the-fitted-geometry-in-your-adapter).
4. **Verify feedback.** [Check the views](#check-the-views) with motion disabled, test path refusals and fault reporting, and complete the [hardware safety checks](#hardware-safety) with your site operator.
5. **Check the model.** Run the [full protocol check](models.md#full-protocol-check) with the model preset, deployment and harness preset you plan to use.
6. **Run one task.** Once the operator has verified the [starting pose](#starting-an-episode), run the [Python example](#wire-a-trial-in-python) from your controller.
7. **Score the trial.** Review the saved frames, fill in `label.json` and [update the metrics](metrics.md#review-a-physical-run).

| Interface | What to implement |
|---|---|
| Cartesian | The four [Backend](../we_harness/backends/base.py) methods below, calibrated RGB views, the table height, step limits and a safety envelope. Start with the [no-depth preset](#cartesian-mode). This mode has no `move_both` or `set_arm_joints`. |
| Full harness | The Cartesian requirements, plus [JointPaths](#joint-mode), kinematics, body geometry, calibrated depth and segmentation. Set `step_mode = "joint"`. |

Both interfaces assume the reference link names, joint layout and hand model. A different robot may need changes to the URDF reader, kinematics, hand library and tool descriptions. Install the [robot assets](assets.md) first, and run the examples from the repository root.

## Adapter reference

Both modes require the four methods of [Backend](../we_harness/backends/base.py). Name the sides `left` and `right`, and report poses in the robot base frame. Every command method returns a [StepOutcome](#reporting-motion-outcomes), and the next snapshot must reflect the measured result.

| Required in both modes | Input | Return | MuJoCo |
|---|---|---|---|
| `snapshot` | `with_images=True` by default | A fresh `Snapshot` with the time, poses (m, wxyz), 20 measured angles per hand (deg), table height (m), cameras and faults, plus three JPEG images when requested. | [ReferenceRobot](../we_harness/backends/reference.py) |
| `step_arm` | Side, displacement in the base frame (m), rotation vector about the tool center point (TCP, deg), note | `StepOutcome` | [SimJoints](../we_harness/backends/joints.py) |
| `step_hand` | Side, 20 absolute joint targets (deg), note | `StepOutcome` | [SimJoints](../we_harness/backends/joints.py) |
| `step_arm_hand` | An arm step and a hand target on the same side, note | `StepOutcome`. Refuse if the driver cannot coordinate the two. | [SimJoints](../we_harness/backends/joints.py) |

Also set `backend.table_z`, the positive step limits `max_step_m` and `max_step_deg`, and the controller-enforced `backend.envelope`, which holds the XYZ bounds `box_min` and `box_max` and the floors `tip_floor_m` and `housing_floor_m`. For a tilted table, call `set_table_plane((slope_x, slope_y, z0))`. Read the [coordinate conventions](#coordinate-conventions) before connecting the cameras.

### Cartesian mode

Set `step_mode = "tcp"`, as in [backend-tcp.json](../configs/backend-tcp.json), and start with the [no-depth preset](../configs/harness.v2-no-depth.json), which needs only RGB. The model then gets 11 tools: it can move one arm at a time and preview supported finger motions. A `move_palm` request goes straight to stepped execution, with each step starting from the measured pose, so a refusal can leave the arm partway to the target.

For a two-stage `move_palm`, use `approach`. Arm previews, arbitrary waypoints, hand shape changes during travel, arm swing overrides, carried-object assumptions and pressure targets all need joint planning. Straight [contact probes](#approach-until-blocked) need explicit support in the adapter. With only the four base methods, `close_hand` on both hands closes the left hand first, then the right.

### Joint mode

Set `step_mode = "joint"`, supply the fitted `kin` and `body` objects, and implement **all** the methods below in addition to the four above. The names match [JointPaths](../we_harness/backends/contract.py) and the working [SimJoints implementation](../we_harness/backends/joints.py). Path checking and execution are separate methods. A seven-angle vector describes one arm, and a 14-angle vector lists the left arm first. Arm paths use radians and hand targets use degrees.

| Required method | Input | Return |
|---|---|---|
| `arm_now` | None | 14 measured angles (rad) |
| `arm_joints` | Side | Seven measured angles (rad) |
| `arm_command_now` | Side | Seven commanded angles (rad) |
| `hand_command_deg` | Side | 20 commanded hand angles (deg) |
| `arm_joint_limits_deg` | Side | Lower and upper bounds for the seven joints (deg) |
| `wrist_envelope` | None | J6/J7 breakpoints and planning margin (rad) |
| `ik_rest` | Side | Preferred joint angles (rad), weights and gain, or `None` |
| `tcp_from_joints`, `tcp_of` | Side and seven or 14 angles (rad), respectively | TCP position (m) and a SciPy `Rotation` |
| `arm_path_to` | Side, displacements (m), rotation vectors (deg), optional start (14 angles, rad) and waypoint limit | Sequence of seven-angle waypoints (rad) |
| `check_path` | Rows of 14 arm angles and a dictionary of both hands' angles, **all in radians** | An empty string if accepted, otherwise the reason for refusal |
| `check_arm_path` | Side, arm path (rad), optional 14-angle start (rad) | Same as `check_path` |
| `hand_path_problems` | Side, hand waypoints (deg) | Same as `check_path` |
| `step_arm_joints` | Side, arm target (rad), optional hand target (deg) | `StepOutcome` |
| `step_arm_path` | Side and arm waypoints (rad) | `StepOutcome` |
| `step_path` | Arm paths (rad), optional hand paths (deg) and holding offsets (rad), keyed by side. All paths have the same length. | `StepOutcome` |
| `step_hands` | Hand targets by side (deg) | `StepOutcome` |
| `hold_at` | Side, arm target and optional holding offset (rad) | `StepOutcome` |
| `press_after_stop` | Side and optional holding offset (rad) | A report whose `words` describe the difference between the commanded and measured TCP positions (mm) |

### Perception and optional feedback

| When needed | Method and input | Return | Example |
|---|---|---|---|
| Presets with depth | `ego_depth()` | A head depth source with depth, masking and projection methods | [Depth reader](../we_robot/depth.py) |
| Segmentation in the adapter | `segment`, `segment_many` with JPEG bytes and image points (px) | Masks and scores, for one object or one per point. A local SAM service can supply these instead. | [ReferenceRobot](../we_harness/backends/reference.py) |
| Filtering out the robot | `robot_points(stride)` | Sampled points on the robot surface in the base frame (m) | [ReferenceRobot](../we_harness/backends/reference.py) |
| Holding error compensation | `holding_offset(side)` | Seven steady holding errors (rad); zeros by default | [Backend](../we_harness/backends/base.py) |
| Table and joint feedback | `finger_over_table(side, hands_deg)`, `near_joint_limits(side, margin_deg)` | The lowest finger part and its height (m) for each target, or the nearby joint limits as text | [SimJoints](../we_harness/backends/joints.py) |
| Resource cleanup | `close()` | Releases the adapter's resources on exit. Override the default no-op for hardware. | [ReferenceRobot](../we_harness/backends/reference.py) |

For the optional RealSense reader, supply a local `ego_depth.json`, a calibrated color transform and the Linux V4L2 utilities. See also [local SAM setup](assets.md#optional-segmentation) and [finger clearance](#finger-clearance).

## Hardware safety

The robot's protective functions must stay active even if the model or the harness goes offline. Safety is split across three layers.

| Layer | Responsibility |
|---|---|
| WEDex Harness | Validates tool arguments, plans motion within the reported limits and interprets feedback. It checks sampled paths, so it can miss a collision between waypoints. |
| Your adapter | Reads fresh measurements and rejects stale state, faults and invalid targets. Before sending any command, it checks the full path against the calibrated workspace, the table, joint and speed limits, self-collision and the clearance between the arms, including hands, cameras and mounts. The same checks apply to direct joint commands and coordinated moves. |
| Robot controller and workcell safeguards | Enforce motion limits during execution, handle tracking faults and loss of communication, and provide independent protective stops and emergency stops. |

### Reporting motion outcomes

| What happened | What the adapter returns |
|---|---|
| Refused before moving | `executed=False` and a `refusal` reason. |
| Some waypoints ran before a later segment was refused | `executed=True`, the reason and `detail={"refused_after_waypoints": completed, "of": total}`. The arm motion tools report `ended_short` and skip the later calls of that decision. |
| Tracking stalled | `detail["last_stop"]` with `progress`, `joint`, `lag_deg` and `lag_mm` (TCP lag). |
| Safety stop latched | `safety_stop=True`. Block further commands and leave recovery to the authorized operator. |

`executed=True` can also describe a motion that was only partly completed, and a probe can return `ok=True` after contact, so check the tool's `stop` field for `arrived`, `blocked` or another reason. After a refusal or an early stop, the loop skips the remaining calls of that decision.

The executor checks for faults before and after each motion, and a fault found there ends the episode as `safety_stop`. The adapter must enforce its own checks throughout execution.

**Contact feedback.** A finger can stop because it touched a key, hit another surface or reached a joint limit. The [probe](#approach-until-blocked) and [grasp](#detecting-a-stalled-grasp) tools interpret this motion feedback. They do not limit force and do not protect people.

**Before physical trials**, follow the manufacturer's instructions and your site's risk assessment. With actuation disabled, verify frames, limits, command refusals and fault reporting. Use measured calibration and collision geometry validated for the actual installation; the [simulation meshes](assets.md#robot-geometry) only approximate the camera assembly. Have qualified personnel validate stopping distances, safeguards and recovery under the site's commissioning procedure before enabling model control.

## Starting an episode

In the physical benchmark, both arms are reset and both hands opened before the harness takes its first observation. [The reset file](../configs/reset.json) lists the two seven-joint targets in degrees, and the [posture library](../we_robot/hands/library.py) supplies the other 40 angles. MuJoCo starts directly at these angles. The downward working pose used by the keyboard script is reached later, through a tool call.

On hardware, the reset is the job of the operator and the controller. Use measured feedback to confirm a safe start. A reset target does not define the path from the current pose, so clear obstacles and plan the reset with your own safety system.

At startup and with every new observation, the harness checks that all three images decode at the expected size, and the builder rejects an invalid first snapshot. During a run, a missing view or a faulty observation ends the episode as `infra_failure` before the next model request. Each JPEG must be at least 1,000 bytes, and with depth enabled the first depth frame must have at least 30% positive finite values. Hardware adapters also need their own check for frame freshness and must report stale frames as snapshot faults.

## Check the views

Set `WEDEX_URDF` before the harness is imported in your controller process. For the fitted station, open a fresh shell and run the offline check first.

```sh
export WEDEX_URDF="$PWD/local/fitted/robot.urdf"
uv run --locked python -m examples.station local/fitted --geometry
```

Add `--no-depth` for an RGB-only station. Then, with actuation disabled, pass your configured `backend` and the `embodiment` returned by the [station loader](../configs/hardware-example/README.md#6-use-the-fitted-geometry-in-your-adapter) to [observe_only](../examples/integration.py).

```python
from pathlib import Path
from examples.integration import observe_only

result = observe_only(backend, embodiment, Path("outputs/observation"))
assert result.outcome == "gave_up", result.reason
```

The script records the first decision and then calls `give_up` on purpose. It uses the no-depth preset, makes no API calls and closes `backend` at the end. Inspect `outputs/observation/frames/001/`, `system_prompt.txt` and `tools.json`, and check that left and right match the hardware and that known landmarks project to the right pixels. For the full harness, verify depth separately.

## Wire a trial in Python

The [integration example](../examples/integration.py) runs one task from the catalog. Your controller supplies a freshly configured adapter, its robot description and a function `authorize_start(task_id, instruction)`, which must return `True` only when the operator and the controller approve this trial. Keep the per-command checks and protective stops active throughout.

**Calling `run_trial` can move the robot.** The example below uses the full harness and [Balls into a bin](../tasks/README.md#balls-into-a-bin). Load the provider before opening the adapter, and have an operator at the emergency stop.

```python
import json
from pathlib import Path
from examples.integration import run_trial
from we_harness import HARNESS_ROOT, providers

configs = HARNESS_ROOT / "configs"
preset = json.loads((configs / "models/astra-6-3-high.json").read_text())
provider = providers.make(preset)

# Call this from your controller with a new adapter for each trial.
def play_one_trial(backend, embodiment, authorize_start):
    return run_trial(
        backend, embodiment, provider,
        task_id="T01", output=Path("outputs/balls-01"),
        authorize_start=authorize_start,
        config=configs / "harness.v2.json",
    )
```

For a Cartesian adapter without depth, use `configs / "harness.v2-no-depth.json"`. If the [model needs a deployment file](models.md#choose-a-client), pass its parsed JSON to `providers.make` as `deployment=`, and use the same settings for the protocol check. The protocol check runs on the simulated joint adapter, so for a Cartesian adapter also check the tool list saved by `observe_only` before authorizing a trial.

The helper sends the task instruction to the model and keeps the rubric for the judge. It calls `backend.close()` on exit, including after a refusal or an error, so implement the controller's shutdown procedure in your adapter. If authorization is declined, the helper raises `PermissionError` before the model loop starts.

After the episode, review `outputs/balls-01/frames/` and `turns.jsonl`. The helper creates `label.json` with all six steps unmarked. Fill it in and run the [scorer](metrics.md#review-a-physical-run).

```sh
uv run --locked python -m we_harness.metrics outputs/balls-01
```

## How the MuJoCo example connects

[build_episode](../we_harness/runner.py) connects a provider and a robot to the episode loop. The system prompt takes the workspace and clearance limits from the adapter, and the same executor handles both API and scripted decisions. [ReferenceRobot](../we_harness/backends/reference.py) provides the state, cameras and perception, and [SimJoints](../we_harness/backends/joints.py) implements the [JointPaths interface](../we_harness/backends/contract.py) for the full tool set.

For example, `move_both` says where each hand should go. The harness plans a synchronized path, asks the adapter to check the whole path and calls `step_path` once for both arms; the next observation shows the measured poses. If any waypoint is invalid, the adapter must reject the whole path before moving.

The [path planner](../we_harness/paths.py) and [inverse kinematics](../we_robot/body.py) turn motion requests into joint waypoints. The simulation adapter samples between waypoints, sets the joint positions and calls MuJoCo to update the geometry and detect contacts. An obstacle stops the motion at the last clear sample, and the adapter reports the stop through `StepOutcome`. On hardware, the driver sends the trajectory to the controller, reads the measured joint positions and reports stops through the same interface.

## What changes on hardware

| Component | Reference simulation | Physical adapter |
|---|---|---|
| Agent | Full v2 protocol, v4 prompt, normal tool validation and context rotation | The same protocol, with your robot description, limits and task |
| Cameras | Head RGB at 640 × 480 and wrists at 1280 × 720 by default, with vertical fields of view of 58° and 68°. The wrist cameras move with their mounts. The virtual optical centers sit 3 mm forward of the head frame and 1 mm forward of each wrist frame. The overview and keyboard views are used only for replays. | Synchronized images, intrinsics, distortion and measured transforms, with the wrist poses updated every frame |
| Perception | SAM 2.1 on RGB with `--segmentation sam2`, or rendered object masks by default. Both use aligned synthetic head depth and geometry IDs to filter out robot pixels. | Registered measured depth, filtering of robot points and image segmentation. The SAM client can call a local service. |
| Geometry | Nominal camera and adapter mounts, a level table, joint limits and coupled wrist limits. The original wrist brackets surround box-shaped camera bodies. | Calibrated offsets, the measured table plane, full collision geometry, station limits and gravity compensation |
| Motion | The robot follows joint waypoints. Conflicts between the arms block a path, and contact with the table or keyboard stops the motion at the last clear sample. | Position and speed limits, self-collision and inter-arm clearance, contact handling, fault recovery and emergency stops |
| Contact | The keys register fingertip contact on fixed surfaces. The simulation pauses while the model thinks. | Measured tracking error, grip force, compliance and slip during holds, with validated stopping distance and holding offsets |
| Scoring | The simulator checks note order, finger choice, the two-handed chord and the release. | Human judges score the task steps and final criteria; the model's claim is recorded separately |

The simulated hands have no motors or force feedback. The sample adapter has no general protection against collisions within one arm or with the fixed stand, so keep the hardware safety checks in the physical controller.

## How key presses are scored

[The keyboard](../we_harness/backends/keys.py) has fixed touch surfaces. Touching the top of a key plays its note, and a touch by the wrong finger resets the sequence. Each approach stops at the last clear sample. A key stays pressed until the touching part moves more than 4 mm away, so a repeated blocked move cannot score twice. The left index finger plays the two left keys and the right index finger the two right keys, releasing after each single note. The chord needs the two presses to overlap. To finish, both index fingertips must lift more than 10 mm above the key tops. The replay's tones are synthesized from the contact log; the model gets only visual feedback and tool results.

## Approach until blocked

With the joint adapter, `move_palm` can probe along a planned path in small increments. The [executor](../we_harness/paths.py) compares the commanded travel with the measured motion along the path. By default, two consecutive steps with less than half the commanded travel confirm a block, and a reported stall can end the probe sooner. If only the last step falls short, the probe reports a block marked `unconfirmed`. The resistance can come from any surface.

A Cartesian adapter can enable straight probes with `supports_probe = True` if it can provide fresh measured positions and stop safely at contact. Straight probes support fewer options; use the joint interface for coordinated trajectories, pressing and holding.

For a joint probe with `until_blocked_mm`, leaving out `press_mm` or setting it to `null` or `0` keeps the last command. A positive `press_mm` requests a hold target up to 10 mm past the contact point along the path, and never short of the last command. `hold` reports the commanded and measured distances.

A continuous `move_palm` with `stop_on_contact=true` can also report `stopped_on_contact` from the adapter's feedback. The [keyboard recordings](../examples/keyboard/README.md) show both approaches.

## Detecting a stalled grasp

[close_hand](../we_harness/actions.py) closes the selected posture in steps, checking the measured finger travel and any growing joint lag against each command. For a pinch, an opening that stays steady but wider than commanded can also stop the closing. Read `stopped_at`, `finger_stops`, `stop_note` and `hold_command` together: the overall `all_closing_fingers_stopped` flag can be true while one finger is still moving, so a stable grasp needs a separate check.

The [feedback tests](../tests/test_closing_feedback.py) inject resistance into the joint readings and compare the results with free motion. They test the decision logic only: the simulated fingers follow prescribed positions and have no motor current, tactile sensing or calibrated compliance.

## Coordinate conventions

Use meters, one shared world frame and unit quaternions in `wxyz` order. A camera's `T_world_optical` maps OpenCV optical coordinates (right, down, forward) to world coordinates. Supply intrinsics and distortion for the actual image size, and name the cameras `ego_camera`, `wrist_left` and `wrist_right`. The two wrist transforms must move with the robot: for a wrist camera, multiply the flange pose in world coordinates, `T_world_flange`, by `T_flange_optical`. Use `project`, `pixel_on_plane` and `triangulate` in [geometry.py](../we_harness/geometry.py) to check known landmarks. The [mount fitter](../we_robot/hand_mount_fit.py) estimates the hand translations from wrist observations.

The reference TCP is 103 mm along the flange's negative y axis. Hand angles are ordered thumb, index, middle, ring and little finger, with four joints per finger: CMC flexion, CMC abduction, MCP and IP for the thumb, and MCP flexion, MCP abduction, PIP and DIP for the other fingers. Commands use degrees; kinematics and arm joint paths use radians.

## Finger clearance

An adapter can implement `finger_collision_checker(side)` for the installed hand. The harness uses it for direct joint commands, fingertip targets and hand shape transitions, including transitions during arm motion. The checker is an object with two methods:

- `clearance(q, ignore_fingers=None)` takes 20 angles in radians.
- `path_clearance(q_from, q_to, samples=21, ignore_fingers=None)` checks the interpolated path, including both endpoints.

Both return the smallest signed gap in meters and the closest pair of link names; a negative gap means overlap. The posture library passes intentional contact pairs as finger names, with `*` matching any finger. Keep the controller's safety checks active for every path.

The [default checker](../we_robot/hands/collision.py) tests each finger against the other four fingers and the palm of the same hand. It skips palm neighbors within two moving joints and the fixed gap between the proximal links of the ring and little fingers. An intentional pinch can exempt pairs of fingers, but a wildcard never exempts contact with the palm.

The URDF checker reports pairs within 6 mm; a result of `(9.0, None)` means it found no pair in that range. The planner uses the gaps to choose a route. `actions.refuse_finger_contact` is false in all four presets, so a failed finger clearance check on its own only produces a warning. The flag of the same name in `backend.json` is for your adapter. Separately, the adapter checks the gap between the two hands and can reject the whole motion before it runs.

If `meshes/collision/collision_parts.json` exists beside the URDF, the checker uses it. The [downloadable assembly](assets.md#robot-geometry) uses the URDF shapes with MuJoCo's convex hulls. A different decomposition can change the closest links, the reported distance and the chosen route, so use geometry validated for your hand. The schematic unit tests use only finger samples. Mount calibration keeps the stored pad centers when the fingertip meshes and their local frames match the reference hand.
