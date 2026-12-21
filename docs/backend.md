# Connect your robot

The model requests a tool. The harness plans the motion and calls your Python adapter. The adapter sends commands to the controller and returns measured feedback. Use the [MuJoCo adapter](../we_harness/backends/reference.py) and its [joint controller](../we_harness/backends/joints.py) as working examples.

## Integration order

1. **Choose an interface.** Compare your arms, hands and cameras with the [reference robot](assets.md#robot-geometry). Choose a row below.
2. **Prepare the station.** Supply hand–eye calibration and follow the [station guide](../configs/hardware-example/README.md). It turns recorded measurements into a fitted URDF, camera transforms and limits.
3. **Implement the adapter.** Start with [adapter reference](#adapter-reference). Connect your drivers and apply the [fitted geometry](../configs/hardware-example/README.md#6-use-the-fitted-geometry-in-your-adapter).
4. **Verify feedback.** [Check the views](#check-the-views) with motion disabled. Test path refusals and fault reporting. Complete the [hardware safety checks](#hardware-safety) with your site operator.
5. **Check the model.** Run the [full protocol check](models.md#full-protocol-check) with the preset, deployment and harness you plan to use.
6. **Run one task.** Use the [Python example](#wire-a-trial-in-python) from your controller after the operator verifies the [starting pose](#starting-an-episode).
7. **Score the trial.** Review the saved frames, fill in `label.json` and [refresh the metrics](metrics.md#review-a-physical-run).

| Integration | What to implement |
|---|---|
| Cartesian | The four [Backend](../we_harness/backends/base.py) methods below, calibrated RGB views, table height, step limits and a safety envelope. Start with the [no-depth preset](#cartesian-mode). This mode omits `move_both` and `set_arm_joints`. |
| Full harness | Add [JointPaths](#joint-mode), kinematics, body geometry, calibrated depth and segmentation. Set `step_mode = "joint"`. |

Both interfaces use the reference link names, joint layout and hand model. A different robot may need changes to the URDF reader, kinematics, hand library and tool descriptions. Install the [robot assets](assets.md) first and run the examples from the repository root.

## Adapter reference

Both modes require the four methods in [Backend](../we_harness/backends/base.py). Use `left` and `right` as side names. Report poses in the robot base frame. All command methods return a [StepOutcome](#reporting-motion-outcomes). The next snapshot must reflect the measured result.

| Required in both modes | Input | Return | MuJoCo |
|---|---|---|---|
| `snapshot` | `with_images=True` by default | Fresh `Snapshot` with time, poses (m, wxyz), 20 measured angles per hand (deg), table height (m), cameras and faults. Include three JPEGs when requested. | [ReferenceRobot](../we_harness/backends/reference.py) |
| `step_arm` | Side, base-frame displacement (m), rotation vector about the tool center point (TCP, deg), note | `StepOutcome` | [SimJoints](../we_harness/backends/joints.py) |
| `step_hand` | Side, 20 absolute joint targets (deg), note | `StepOutcome` | [SimJoints](../we_harness/backends/joints.py) |
| `step_arm_hand` | One arm step and hand target on the same side, note | `StepOutcome`. Refuse if the driver cannot coordinate both. | [SimJoints](../we_harness/backends/joints.py) |

Set `backend.table_z`, the positive step limits `max_step_m` and `max_step_deg`, and the controller-enforced `backend.envelope`. Supply XYZ bounds in `box_min` and `box_max`, and the floors `tip_floor_m` and `housing_floor_m`. For a tilted surface, use `set_table_plane((slope_x, slope_y, z0))`. Check the [coordinate conventions](#coordinate-conventions) before connecting the cameras.

### Cartesian mode

Set `step_mode = "tcp"` as in [backend-tcp.json](../configs/backend-tcp.json) and use the [no-depth preset](../configs/harness.v2-no-depth.json) to start with RGB alone. The model receives 11 tools. It can move one arm at a time and preview supported finger motions. A `move_palm` request goes straight to stepped execution. Each step uses the measured pose. A refusal can leave the arm partway to the target.

For `move_palm`, use `approach` for a two-stage move. Arm previews, arbitrary waypoints, hand shape changes during travel, arm swing overrides, carried-object assumptions and pressure targets require joint planning. Straight [contact probes](#approach-until-blocked) require explicit adapter support. With only the four base methods, `close_hand` for both hands closes the left first, then the right.

### Joint mode

Set `step_mode = "joint"`, supply the fitted `kin` and `body` objects, and implement **all** methods below in addition to the four above. The names match [JointPaths](../we_harness/backends/contract.py) and the working [SimJoints implementation](../we_harness/backends/joints.py). The adapter implements path checks and execution separately. A seven-angle vector describes one arm. A 14-angle vector lists the left arm first. Use radians for arm paths and degrees for hand targets.

| Required method | Input | Return |
|---|---|---|
| `arm_now` | None | 14 measured angles (rad) |
| `arm_joints` | Side | Seven measured angles (rad) |
| `arm_command_now` | Side | Seven commanded angles (rad) |
| `hand_command_deg` | Side | 20 commanded hand angles (deg) |
| `arm_joint_limits_deg` | Side | Lower and upper bounds for seven joints (deg) |
| `wrist_envelope` | None | J6/J7 breakpoints and planning margin (rad) |
| `ik_rest` | Side | Preferred joint angles (rad), weights and gain, or `None` |
| `tcp_from_joints`, `tcp_of` | Side and seven or 14 angles (rad), respectively | TCP position (m) and a SciPy `Rotation` |
| `arm_path_to` | Side, displacements (m), rotation vectors (deg), optional start (14 radian values) and waypoint limit | Sequence of seven-angle waypoints (rad) |
| `check_path` | Rows of 14 arm angles and a dictionary of both hands’ angles, **all in radians** | Empty string for acceptance or a refusal reason |
| `check_arm_path` | Side, arm path (rad), optional 14-angle start (rad) | Same check result |
| `hand_path_problems` | Side, hand waypoints (deg) | Same check result |
| `step_arm_joints` | Side, arm target (rad), optional hand target (deg) | `StepOutcome` |
| `step_arm_path` | Side and arm waypoints (rad) | `StepOutcome` |
| `step_path` | Arm paths (rad), optional hand paths (deg) and holding offsets (rad), keyed by side. Paths have equal length. | `StepOutcome` |
| `step_hands` | Hand targets by side (deg) | `StepOutcome` |
| `hold_at` | Side, arm target and optional holding offset (rad) | `StepOutcome` |
| `press_after_stop` | Side and optional holding offset (rad) | Report with `words` describing the difference between commanded and measured TCP positions (mm). |

### Perception and optional feedback

| When needed | Method and input | Return | Example |
|---|---|---|---|
| Depth-enabled preset | `ego_depth()` | Head depth source with depth, masking and projection methods | [Depth reader](../we_robot/depth.py) |
| Segmentation in the adapter | `segment`, `segment_many` with JPEG bytes and image points (px) | Masks and scores for one object or one per point. A local SAM service can supply these instead. | [ReferenceRobot](../we_harness/backends/reference.py) |
| Robot filtering | `robot_points(stride)` | Sampled robot surface points in the base frame (m) | [ReferenceRobot](../we_harness/backends/reference.py) |
| Holding error compensation | `holding_offset(side)` | Seven steady holding errors (rad). Defaults to zeros. | [Backend](../we_harness/backends/base.py) |
| Table and joint feedback | `finger_over_table(side, hands_deg)`, `near_joint_limits(side, margin_deg)` | Lowest finger part and height (m) per target, or nearby joint limits as text, respectively | [SimJoints](../we_harness/backends/joints.py) |
| Resource cleanup | `close()` | Release the adapter’s resources on exit. Override the default no-op for hardware. | [ReferenceRobot](../we_harness/backends/reference.py) |

For the optional RealSense reader, supply a local `ego_depth.json`, calibrated colour transform and Linux V4L2 utilities. See [local SAM setup](assets.md#optional-segmentation) and [finger clearance](#finger-clearance).

## Hardware safety

Keep the robot’s protective functions active even if the model or harness goes offline.

| Layer | Responsibility |
|---|---|
| WEDex Harness | Validate tool arguments, plan motion within the reported limits, and interpret feedback. A sampled path can miss a collision between waypoints. |
| Your robot backend | Read fresh measurements and reject stale state, faults or invalid targets. Before sending any command, check the full path against the calibrated workspace, table, joint and speed limits, self-collision and clearance between arms. Include hands, cameras and mounts. Apply the same checks to direct joint commands and coordinated moves. |
| Robot controller and workcell safeguards | Enforce motion limits during execution. Handle tracking faults and loss of communication. Provide independent protective stops and emergency stops. |

### Reporting motion outcomes

| What happened | What the backend returns |
|---|---|
| Refused before motion | `executed=False` and a `refusal` reason. |
| Some waypoints ran before a later segment was refused | `executed=True`, the reason and `detail={"refused_after_waypoints": completed, "of": total}`. The arm motion tools report `ended_short` and skip later calls in that turn. |
| Tracking stalled | Set `detail["last_stop"]` with `progress`, `joint`, `lag_deg` and `lag_mm` (TCP lag). |
| Safety stop latched | Block further commands and return `safety_stop=True`. Leave recovery to the authorized operator. |

`executed=True` can describe a partially completed motion. A probe can return `ok=True` after contact. Check the tool's `stop` field for `arrived`, `blocked` or another stop reason. After a refusal or early stop, the loop skips remaining calls in that turn.

The executor checks for faults before and after motion. A fault detected there ends the episode as `safety_stop`. The backend must enforce its own checks throughout execution.

**Contact feedback.** A finger can stop because it touched a key, hit another surface or reached a joint limit. The [probe](#approach-until-blocked) and [grasp](#detecting-a-stalled-grasp) tools interpret motion feedback. Neither provides a force limit or personnel protection.

**Before physical trials**, follow the manufacturer's instructions and the site's risk assessment. Verify frames, limits, command refusals and fault reporting with actuation disabled. Use measured calibration and collision geometry validated for the actual installation. The [simulation meshes](assets.md#robot-geometry) approximate the camera assembly. Have qualified personnel validate stop distances, safeguards and recovery under the site's commissioning procedure before enabling model control.

## Starting an episode

The physical benchmark resets both arms and opens both hands before the harness takes its first observation. [The reset file](../configs/reset.json) lists the two seven-joint targets in degrees. The [posture library](../we_robot/hands/library.py) supplies the other forty angles. MuJoCo starts directly at these angles. The downward working pose used by the keyboard script is a later tool action.

On hardware, reset belongs to the operator and controller. Use measured feedback to verify a safe start. A reset target says nothing about the path from the current pose. Clear obstacles and plan the reset with your own safety system.

At startup and on every new observation, the harness checks that all three images decode at the expected dimensions. The builder rejects an invalid initial snapshot. During a run, a missing view or a faulty observation ends the episode as `infra_failure` before the next model request. Each JPEG must be at least 1,000 bytes. Depth-enabled configurations require at least 30% positive finite values in the initial depth frame. Hardware adapters also need their own frame freshness check. Report stale frames through snapshot faults.

## Check the views

Set `WEDEX_URDF` before importing the harness in your controller process. For the fitted station, use a fresh shell and run the offline check first.

```sh
export WEDEX_URDF="$PWD/local/fitted/robot.urdf"
uv run --locked python -m examples.station local/fitted --geometry
```

Add `--no-depth` for an RGB-only station. With actuation disabled, pass your configured `backend` and the `embodiment` returned by the [station loader](../configs/hardware-example/README.md#6-use-the-fitted-geometry-in-your-adapter) to [observe_only](../examples/integration.py).

```python
from pathlib import Path
from examples.integration import observe_only

result = observe_only(backend, embodiment, Path("outputs/observation"))
assert result.outcome == "gave_up", result.reason
```

The script records the first turn and deliberately calls `give_up`. It uses the no-depth preset, makes no API calls and closes the backend. Inspect `outputs/observation/frames/001/`, `system_prompt.txt` and `tools.json`. Check that left and right match the hardware and that known landmarks project to the right pixels. Verify depth separately for the full harness.

## Wire a trial in Python

The [integration example](../examples/integration.py) runs one catalog task. Your controller supplies a fresh configured adapter, its robot description and a function `authorize_start(task_id, instruction)`. The function must return `True` only when the operator and controller approve this trial. Keep per-command checks and protective stops active throughout.

**Calling `run_trial` can move the robot.** The example below uses the full harness and [Balls into a bin](../tasks/README.md#balls-into-a-bin). Load the provider before opening the adapter. Have an operator guard the emergency stop.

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

For a Cartesian adapter without depth, use `configs / "harness.v2-no-depth.json"`. If the [model requires a deployment file](models.md#choose-a-client), pass its parsed JSON as `deployment=` to `providers.make`. Use the same settings for preflight. The protocol check uses the simulated joint adapter. For a Cartesian adapter, also check the actual tool list saved by `observe_only` before authorizing a trial.

The helper sends the task instruction to the model and keeps the rubric for the judge. It calls `backend.close()` on exit, including on refusal or error. Implement the controller’s shutdown procedure in your adapter. If authorization is declined, the helper raises `PermissionError` before the model loop starts.

After the episode, review `outputs/balls-01/frames/` and `turns.jsonl`. The helper creates `label.json` with all six steps unmarked. Fill it in and run the [scorer](metrics.md#review-a-physical-run).

```sh
uv run --locked python -m we_harness.metrics outputs/balls-01
```

## How the MuJoCo example connects

[build_episode](../we_harness/runner.py) binds a provider and a robot to the episode loop. The system prompt draws workspace and clearance limits from the backend. The same executor handles both API and scripted decisions. [ReferenceRobot](../we_harness/backends/reference.py) provides state, cameras and perception. [SimJoints](../we_harness/backends/joints.py) implements the [JointPaths interface](../we_harness/backends/contract.py) for the full tool set.

For example, `move_both` specifies where each hand should go. The harness plans a synchronized path, asks the adapter to check the entire path, and calls `step_path` once for both arms. The next observation shows the measured poses. Reject the entire path before moving if any waypoint is invalid.

The [path planner](../we_harness/paths.py) and [inverse kinematics](../we_robot/body.py) turn motion requests into joint waypoints. The simulation adapter samples between waypoints, sets joint positions and calls MuJoCo to update the geometry and detect contacts. An obstacle stops the motion at the previous clear sample. The adapter reports the stop through `StepOutcome`. On hardware, the driver sends the trajectory to the controller, reads measured joint positions and supplies stop feedback through the same interface.

## What changes on hardware

| Component | Reference simulation | Physical adapter |
|---|---|---|
| Agent | Full v2 protocol, v4 prompt, normal tool validation and context rotation | Same protocol with your robot description, limits and task |
| Cameras | Default head RGB at 640 × 480, wrists at 1280 × 720. Vertical fields of view are 58° and 68°. The wrists follow the mounts. Virtual optical centres sit 3 mm forward of the head frame and 1 mm forward of each wrist frame. The overview and keyboard views are reserved for replay. | Supply synchronized images, intrinsics, distortion and measured transforms. Update the wrist poses every frame. |
| Perception | SAM 2.1 on RGB with `--segmentation sam2`, or rendered object masks by default. Both modes use aligned synthetic head depth and geometry IDs to filter robot pixels. | Register measured depth, filter robot points and provide image segmentation. The SAM client can call a local service. |
| Geometry | Nominal camera and adapter mounts, a level table, joint limits and coupled wrist limits. The original wrist brackets surround box-shaped camera bodies. | Use calibrated offsets, the measured table plane, full collision geometry, station limits and gravity compensation. |
| Motion | The robot follows joint waypoints. Cross-arm conflicts block a path. Contact with the table or keyboard stops motion at the last clear sample. | Enforce position and speed limits, self-collision and inter-arm clearance, contact handling, fault recovery and emergency stops. |
| Contact | The keys register fingertip contact on fixed surfaces. The simulation pauses while the model thinks. | Measure tracking error, grip forces, compliance and slip during holds. Validate stopping distance and holding offsets. |
| Scoring | The simulator checks note order, finger choice, the two-handed chord and release. | Human judges use the task steps and final criteria. Record the model's claim separately. |

The hands have no simulated motors or force feedback. The sample backend omits general same-arm collision protection and collisions with the fixed stand. Keep hardware safety checks in the physical controller.

## How key presses are scored

[The keyboard](../we_harness/backends/keys.py) has fixed touch surfaces. Contact with the top of a key triggers a note, and a contact from the wrong finger resets the sequence. Each approach stops at the last clear sample. A key stays active until the touching part moves more than 4 mm away. This prevents a repeated blocked move from scoring twice. Use the left index finger on the two left keys and the right index finger on the two right keys. Release after each single note. The chord needs overlapping presses. To finish, both index fingertips must lift more than 10 mm above the key tops. The replay synthesizes tones from the contact log. The agent gets visual feedback and tool results.

## Approach until blocked

With the joint adapter, `move_palm` can probe along a planned path in small increments. The [executor](../we_harness/paths.py) compares commanded travel with measured motion along the path. By default, two consecutive steps below half the commanded travel confirm a block. A reported stall can end the probe sooner. If only the last step falls short, the probe reports a block marked `unconfirmed`. Resistance can come from any surface.

A Cartesian adapter can opt into straight probes with `supports_probe = True` if it can provide fresh measured positions and stop safely at contact. That path supports fewer options. Use the joint interface for coordinated trajectories, pressure and hold behavior.

For a joint probe with `until_blocked_mm`, omitting `press_mm` or setting it to `null` or `0` keeps the last command. A positive `press_mm` requests a hold target up to 10 mm past the contact point along the path. The target stays at least as far along as the last command. Check `hold` for the commanded and measured distances.

A continuous `move_palm` with `stop_on_contact=true` can also report `stopped_on_contact` from backend feedback. The [keyboard recordings](../examples/keyboard/README.md) show both approaches.

## Detecting a stalled grasp

[close_hand](../we_harness/actions.py) closes a selected posture in steps. It checks measured finger travel and growing joint lag against each command. For a pinch, a stable opening that remains wider than commanded can also stop the closure. Read `stopped_at`, `finger_stops`, `stop_note` and `hold_command` together. The aggregate `all_closing_fingers_stopped` flag can be true while an individual finger still moves. A stable grasp requires a separate check.

The [feedback tests](../tests/test_closing_feedback.py) inject resistance into the joint readings and compare the results with free motion. This tests the decision logic. The simulated fingers follow prescribed positions and have no motor current, tactile sensing or calibrated compliance.

## Coordinate conventions

Use metres, a shared world frame and unit quaternions in `wxyz` order. A camera's `T_world_optical` maps OpenCV optical coordinates (right, down, forward) to world coordinates. Supply intrinsics and distortion for the actual image size. Name the cameras `ego_camera`, `wrist_left` and `wrist_right`. The two wrist transforms must follow the robot. For a wrist camera multiply the flange pose in world coordinates expressed as `T_world_flange` by `T_flange_optical`. Use `project`, `pixel_on_plane` and `triangulate` in [geometry.py](../we_harness/geometry.py) to check known landmarks. The [mount fitter](../we_robot/hand_mount_fit.py) estimates hand translations from wrist observations.

The reference TCP is 103 mm along the flange's negative y axis. Hand angles follow thumb, index, middle, ring and little finger, with four joints per finger. The thumb uses CMC flexion, CMC abduction, MCP and IP. Each other finger uses MCP flexion, MCP abduction, PIP and DIP. Commands use degrees. Kinematics and arm joint paths use radians.

## Finger clearance

An adapter can implement `finger_collision_checker(side)` for the installed hand. The harness uses it for direct joint commands, fingertip targets and hand shape transitions, including transitions during arm motion. Return an object with these methods.

- `clearance(q, ignore_fingers=None)` takes 20 angles in radians.
- `path_clearance(q_from, q_to, samples=21, ignore_fingers=None)` checks the interpolated path including both endpoints.

Both return the minimum signed gap in metres and the nearest pair of link names. A negative gap means overlap. The posture library passes intentional contact pairs as finger names, with `*` matching any finger. Keep the controller's safety checks active for every path.

The [default checker](../we_robot/hands/collision.py) tests each finger against the other four fingers and the palm on the same hand. It skips palm neighbours within two moving joints and the fixed gap between the proximal links of the ring and little fingers. An intentional pinch can exempt finger pairs. A wildcard never exempts contact with the palm.

The URDF checker reports pairs within 6 mm. A result of `(9.0, None)` means the search found no pair in that range. The planner uses the gaps to select a route. By default, `actions.refuse_finger_contact` is false in all four presets, so a failed finger clearance check alone produces a warning. The separate flag in `backend.json` belongs to your adapter. The backend separately checks the gap between hands and can reject the entire motion before execution.

The checker uses `meshes/collision/collision_parts.json` beside the URDF if supplied. The [downloadable assembly](assets.md#robot-geometry) uses the URDF shapes with MuJoCo's convex hulls. Decomposition can change the closest links, the reported distance and the route. Use geometry validated for your hand. The schematic unit tests use finger samples only. Mount calibration preserves the stored pad centres when the fingertip meshes and their local frames match the reference hand.
