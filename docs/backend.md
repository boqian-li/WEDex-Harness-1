# Connect a backend

The [episode builder](../we_harness/runner.py) connects a model to your robot. The model requests a tool, the harness plans the action and your backend returns measured feedback. Calls are synchronous.

| Integration | What to implement |
|---|---|
| Cartesian | The four [Backend](../we_harness/backends/base.py) methods below, calibrated RGB views, table height, step limits and a safety envelope. Start with the no-depth preset. This mode omits `move_both` and `set_arm_joints`. |
| Full harness | Add [JointPaths](../we_harness/backends/contract.py), kinematics, body geometry, calibrated depth and segmentation. Set `step_mode = "joint"`. |

For a working example, follow the [MuJoCo adapter](../we_harness/backends/reference.py) and its [joint controller](../we_harness/backends/joints.py). On hardware, start with the [station templates](../configs/hardware-example/README.md) and verify the [safety checks](#hardware-safety) before enabling motion.

## Observations and commands

The tool center point (TCP) is the arm's working frame. Report all measured poses in the robot base frame.

| Method | Input and return value |
| --- | --- |
| `snapshot(with_images=True)` | A fresh `Snapshot` with measured poses, finger joints, table height, camera calibration, JPEG frames and faults. With `False` the images can be omitted. |
| `step_arm(side, dp, rot_deg, note)` | TCP translation in base-frame metres and rotation vector in degrees about the TCP. |
| `step_hand(side, joints_deg, note)` | An absolute target for the 20 hand joints, in degrees. |
| `step_arm_hand(side, dp, rot_deg, joints_deg, note)` | Check and apply both changes as one coordinated command. Refuse if the driver cannot coordinate them. |

Return a [StepOutcome](../we_harness/backends/base.py) for each step. Report the measured end pose in the next snapshot. The harness uses that measurement to check how far the robot moved.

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

## How the MuJoCo example connects

[build_episode](../we_harness/runner.py) binds a provider and a robot to the episode loop. The system prompt draws workspace and clearance limits from the backend. The same executor handles both API and scripted decisions. [ReferenceRobot](../we_harness/backends/reference.py) provides state, cameras and perception. [SimJoints](../we_harness/backends/joints.py) implements the [JointPaths interface](../we_harness/backends/contract.py) for the full tool set.

For example, `move_both` specifies where each hand should go. The harness plans a synchronized path, asks the adapter to check the entire path, and calls `step_path` once for both arms. The next observation shows the measured poses. Reject the entire path before moving if any waypoint is invalid.

The [path planner](../we_harness/paths.py) and [inverse kinematics](../we_robot/body.py) turn motion requests into joint waypoints. The simulation adapter samples between waypoints, sets joint positions and calls MuJoCo to update the geometry and detect contacts. An obstacle stops the motion at the previous clear sample. The adapter reports the stop through `StepOutcome`. On hardware, the driver sends the trajectory to the controller, reads measured joint positions and supplies stop feedback through the same interface.

## Starting an episode

The physical benchmark resets both arms and opens both hands before the harness takes its first observation. [The reset file](../configs/reset.json) lists the two seven-joint targets in degrees. The [posture library](../we_robot/hands/library.py) supplies the other forty angles. MuJoCo starts directly at these angles. The downward working pose used by the scripts is a later tool action.

On hardware, reset belongs to the operator and controller. Use measured feedback to verify a safe start. A reset target says nothing about the path from the current pose. Clear obstacles and plan the reset with your own safety system.

At startup and on every new observation, the harness checks that all three images decode at the expected dimensions. The builder rejects an invalid initial snapshot. During a run, a missing view or a faulty observation ends the episode as `infra_failure` before the next model request. Each JPEG must be at least 1,000 bytes. Depth-enabled configurations require at least 30% positive finite values in the initial depth frame. Hardware adapters also need their own frame freshness check. Report stale frames through snapshot faults.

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

## Integration order

1. Set `WEDEX_URDF` before importing the robot modules. See [assets](assets.md). Supply a calibrated robot description, including mount corrections. The public reader expects the reference link names. If your robot differs, replace the relevant geometry, hand library and tool descriptions.
2. Start with a simulator or recorded frames. Keep actuation disabled. Run [validate_snapshot](../we_harness/backends/contract.py) and compare projected landmarks with measured pixels. Test fault reporting, atomic refusal and stop behavior.
3. Set `backend.table_z`, optional `set_table_plane((slope_x, slope_y, z0))`, positive `max_step_m` and `max_step_deg`, and a controller-enforced `backend.envelope`. The interface checks `box_min` and `box_max` (three-element lists), `tip_floor_m` and `housing_floor_m`. For physical hardware, the [station guide](../configs/hardware-example/README.md) separates the controller envelope from step settings. Its geometry loader applies the same joint corrections to forward kinematics and clearance checks.
4. For the basic adapter use Cartesian steps. Start with `configs/harness.v2-no-depth.json`. For continuous joint paths set `step_mode = "joint"` and implement [JointPaths](../we_harness/backends/contract.py). Provide `kin` and `body` for prediction and clearance. Paths start from measured state. Each validation row pairs a 14-angle vector (left then right) with both hands' angles, all in radians. `step_path` receives arm waypoints in radians and hand targets in degrees. Return an empty string for accepted path checks and a reason for refusals.
5. For depth tools supply `ego_depth()` with the point, mask and projection methods in [depth.py](../we_robot/depth.py). The optional RealSense reader needs a local `ego_depth.json`, a calibrated colour transform and Linux V4L2 utilities. Supply `segment` and `segment_many` or start the [local SAM service](assets.md#optional-segmentation) for the default client.
6. Test your adapter with the observation check below. Review the saved prompt, frames, tools and limits before enabling any motion.

## Wire a trial in Python

Import [observe_only](../examples/integration.py) from your controller. Pass your simulator backend and its robot description (`embodiment`). The helper uses the no-depth preset, reads the first catalog task and captures the views. It deliberately gives up without requesting motion. It closes the backend on exit.

```python
from pathlib import Path
from examples.integration import observe_only

result = observe_only(backend, embodiment, Path("outputs/observation"))
assert result.outcome == "gave_up"
```

For a full trial, use a fresh backend, the [fitted description](../configs/hardware-example/README.md#6-use-the-fitted-geometry-in-your-adapter) and a [provider](models.md#check-the-protocol). Pass only the English instruction to the model. Keep the rubric for scoring.

```python
import json
from pathlib import Path
from we_harness import HARNESS_ROOT
from we_harness.runner import build_episode

def prepare_trial(backend, embodiment, provider, task_id, output, repeat=1):
    tasks = json.loads((HARNESS_ROOT / "tasks/tasks.json").read_text())
    task = next(t for t in tasks if t["id"] == task_id)
    return build_episode(
        backend=backend, embodiment=embodiment, provider=provider,
        task=task["instruction"], task_id=task_id, category=task["category"],
        repeat=repeat, output=Path(output),
    )
```

Pass a task ID from [tasks.json](../tasks/tasks.json) and a new output directory to `prepare_trial`. It checks the initial observation and returns an episode. Calling `episode.run()` starts the model loop and can move the robot. Your controller owns authorization, stop handling and cleanup. On hardware, obtain operator approval and keep an operator at the emergency stop. Close the backend in a `finally` block. Use the [scoring commands](metrics.md) on the output directory.

### Finger clearance

An adapter can implement `finger_collision_checker(side)` for the installed hand. The harness uses it for direct joint commands, fingertip targets and hand shape transitions, including transitions during arm motion. Return an object with these methods.

- `clearance(q, ignore_fingers=None)` takes 20 angles in radians.
- `path_clearance(q_from, q_to, samples=21, ignore_fingers=None)` checks the interpolated path including both endpoints.

Both return the minimum signed gap in metres and the nearest pair of link names. A negative gap means overlap. The posture library passes intentional contact pairs as finger names, with `*` matching any finger. Keep the controller's safety checks active for every path.

The [default checker](../we_robot/hands/collision.py) tests each finger against the other four fingers and the palm on the same hand. It skips palm neighbours within two moving joints and the fixed gap between the proximal links of the ring and little fingers. An intentional pinch can exempt finger pairs. A wildcard never exempts contact with the palm.

The URDF checker reports pairs within 6 mm. A result of `(9.0, None)` means the search found no pair in that range. The planner uses the gaps to select a route. By default, `actions.refuse_finger_contact` is false in all four presets, so a failed finger clearance check alone produces a warning. The separate flag in `backend.json` belongs to your adapter. The backend separately checks the gap between hands and can reject the entire motion before execution.

The checker uses `meshes/collision/collision_parts.json` beside the URDF if supplied. The [downloadable assembly](assets.md#robot-geometry) uses the URDF shapes with MuJoCo's convex hulls. Decomposition can change the closest links, the reported distance and the route. Use geometry validated for your hand. The schematic unit tests use finger samples only. Mount calibration preserves the stored pad centres when the fingertip meshes and their local frames match the reference hand.
