# Set up a physical robot

**Running the keyboard demo?** Go straight to the [simulation quick start](../../README.md#1-run-the-keyboard-demo). MuJoCo provides the poses, table and camera geometry. Leave `WEDEX_URDF` unset in the demo shell.

The tools here read recorded data and write a fitted description for a reference-layout robot. Bring your own hand–eye calibration and hardware adapter. The commands never connect to a controller. For acquisition, use your site's approved procedures and keep an operator at the emergency stop throughout physical motion.

Start with the [interface choices](../../docs/backend.md#integration-order). Steps 1–5 work offline. Keep the original inputs in `local/input/` and use `local/fitted/` for the results. Step 6 shows how your adapter loads them.

## 1. Prepare a private input directory

Start at the repository root after [installing the reference assets](../../docs/assets.md).

```sh
umask 077
mkdir -p local
mkdir local/input && cp configs/hardware-example/*.json local/input/
```

Keep the input files, images and results local. When importing an existing envelope, copy the fields listed in the template. Leave out comments and use `"table_plane": null` for a level table with a measured `table_z`. Paths in [measurements.json](measurements.json) are relative to the input directory. Use metres, seconds, degrees for recorded joint angles and the robot base frame (x forward, y left, z up). Record measured angles at exposure time, before applying any kinematic corrections.

| Input | What to supply |
|---|---|
| [robot.json](robot.json) | Check the arm and hand descriptions, joint bounds, elbow limit, wrist coupling, planning margins and gloves. Fill in `rules.note`. The model sees these facts. Keep identifiers and connection details out. |
| [cameras.json](cameras.json) | For each RGB stream, enter its resolution, fps, 3×3 pixel matrix `K` and five OpenCV coefficients in the order k1, k2, p1, p2, k3. Import `T_world_optical` for the fixed head and `T_flange_optical` for each wrist. |
| [ego_depth.json](ego_depth.json) | For depth tools, use rectified pinhole depth with its own intrinsics, five zero distortion coefficients, model name, fps and metres per raw unit. Depth to head RGB uses nine **column-major** rotation entries and a translation in metres. Leave the correction factor blank for fitting. |
| [envelope.json](envelope.json) | Enter the site's approved XYZ workspace bounds and review every floor, separation, speed, start jump and tracking limit. Leave both table fields blank for a new table measurement. The lower Z bound must be at or above the measured reference height. |
| [backend.json](backend.json) | Review the step mode, translation and rotation increments, requested speeds, body clearance, hand padding, cross-arm and finger clearances. List passive hand joint indices per side, starting at zero. |
| [measurements.json](measurements.json) | Enter seven existing hand–eye joint offsets in degrees per arm, the compressed glove thickness at contact in mm and the observations described below. Use seven zeros only when the supplied calibration has no joint offsets. |

`T_A_B` maps points from B to A. Use four rows of four numbers, ending in `[0,0,0,1]`. Optical axes point right, down and forward. Supply the original camera intrinsics for the recorded resolution, crop and distortion model.

### Hand measurements

The reference robot wears knit gloves. In `robot.json`, edit `hands.gloves` to describe your setup. The five entries in `hands.measured` are observations from the reference robot. Replace them with your measurements or use `[]` until you have them. These fields go into the model prompt.

For calibration, set `glove_mm` in `measurements.json` to the compressed glove thickness at contact. The example uses 2 mm. The 8 mm fingertip offset in the prompt also includes the finger geometry. The silhouette fitter expects dark gloves against a light background.

### Reference defaults

The example requests 0.01 m/s at the TCP, 10°/s at the arm joints in joint mode and 30°/s at the fingers. Map `joint_speed_deg_s` to your motion controller and check it against the approved joint speed limits. Each Cartesian step allows 30 mm and 10°. The controller envelope carries separate speed limits. Finger self-contact defaults to reporting only.

The benchmark uses a fingertip floor of −15 mm relative to the estimated table plane, a wrist camera optical centre floor of 10 mm and a minimum distance of 10 mm between the two hands’ tracked points (TCP and fingertips). The negative floor allows for error in the estimated fingertip height. It is never a target depth. The hardware adapter must also check the full housing, mounts and hand geometry. Verify these limits against your calibration and controller before enabling motion.

The default `joint` mode requires a complete [JointPaths implementation](../../docs/backend.md#integration-order). For a basic Cartesian adapter, use [the TCP example](../backend-tcp.json) as your local `backend.json`. It omits `move_both` and `set_arm_joints`. Review the [planning settings](../../docs/configuration.md#joint-planning) as well. Your adapter must implement the controller limits, passive joints, fault handling and emergency stops. Editing these files does not program a controller.

## 2. Fit the table and depth

Use five placements in order, centre, far, left, right, then centre again. Choose one of these inputs.

- Enter five `[x,y,z]` triples in `table_points_m` for the actual tabletop in base coordinates.
- Leave that array empty and add a `boards` array with five entries like `{"image":"centre.png","inner_corners":[9,6],"square_m":0.03,"thickness_m":0.009}`. Give inner columns then rows, the measured square pitch and the height to the printed face.
- For a different board, each entry can contain `xy_m` and `uv_px` arrays of corresponding planar points and detected pixels, plus `thickness_m`. Centre the board coordinates on its printed face.

With the board removed and table clear, save raw depth images as 2D NumPy `uint16` arrays and list their `.npy` paths in `depth_frames`. For example, `["clear-1.npy","clear-2.npy"]`. Use the device's original Z16 samples.

```sh
uv run --locked python -m we_robot.commissioning surface local/input local/fitted
```

Start each calibration with a fresh output path. The surface command creates `local/fitted`. Use that same directory for mount, arms, overlay and verification. Review `surface.json`, `envelope.json` and `ego_depth.json`. The plane is `z0 + slope_x*x + slope_y*y`. The reference height follows the highest measurement or workspace corner, rounded to millimetres. When replacing an old height, the lower Z bound follows it to preserve the previous margin. Review that bound again before use.

For a robot without depth, add `--no-depth` to the surface command and final check, then select a no-depth harness configuration.

## 3. Fit both hand mounts

Record several hand shapes in each wrist camera against a light background. The fitter expects dark gloves. Under each side in `measurements.json`, add a `wrist` array of records with `image` and `hand_deg`. Each hand vector has 20 entries in [Hand.names](../../we_robot/kinematics.py) order, thumb through little finger.

```sh
WEDEX_URDF="$PWD/assets/local/robot.urdf" uv run --locked python -m we_robot.commissioning mount local/input local/fitted
```

The fitter estimates a translation per pose, then aligns the whole glove silhouette across the two observable hand-base axes. It requires three distinct shapes in agreement. The finger-axis component is diagnostic only. Check the per-shape results and overlap in `mount.json`. The local `robot.urdf` includes the accepted offsets once and references installed meshes by absolute path. Always start from the original assembly.

## 4. Fit joint zeros and gravity compensation

For each side, fill three arrays. Every entry has `arm_deg` (J1 through J7) and `hand_deg` (20 measured angles).

| Array | Recorded observations |
|---|---|
| `poses` | At least six distinct in-air poses, each with an `image` from the head camera. Vary reach and elbow angle. Keep the whole hand visible against a light background. |
| `touches` | Four or more stationary index-finger contacts at different places on the measured table. |
| `validation` | At least two more contacts at separate locations. These check the fit and determine whether to include J5. |

```sh
uv run --locked python -m we_robot.commissioning arms local/input local/fitted
```

The solver aligns projected hand silhouettes and fits contact height over the local plane. It estimates residual zero offsets for J1–J4, adding J5 on a second pass if needed. J2, J4 and J6 have a gravity term in radians per N·m. The forward model adds the original offsets and residuals to measured angles, evaluates gravity torque at those angles and adds compliance times torque. Apply this once in geometry. Keep actuator targets in the controller's convention.

Review `correction.json` for image error, touch residuals relative to `glove_mm` and the selected stage. Each fit and validation contact must be within 4 mm. Poor silhouettes or inconsistent touches require review. For independent acceptance, use fresh observations outside both fitting and selection.

## 5. Verify before integration

Add synchronized frames to `overlays`. Each record contains `ego_camera`, `wrist_left` and `wrist_right` image paths and two objects named `left` and `right`, each with `arm_deg` and `hand_deg`.

```sh
uv run --locked python -m we_robot.commissioning overlay local/input local/fitted
WEDEX_URDF="$PWD/local/fitted/robot.urdf" uv run --locked python -m examples.station local/fitted --geometry
```

Inspect the three PNGs in each `overlay-*` directory. Gold marks the left side and blue the right. Compare both arms and hands in the head view and the corresponding hand in each wrist view. The overlay draws projected surfaces, including hidden points. Check independent contacts, controller limits, stop behaviour and recovery under your site's procedures before authorizing a run.

## 6. Use the fitted geometry in your adapter

Start the hardware process with `WEDEX_URDF` set to the fitted file **before importing the harness**. Load one station per process.

```python
from pathlib import Path
from we_robot.commissioning import calibrated_geometry, camera, load, plane, read

directory = Path("local/fitted")
embodiment, env, views = load(directory)  # depth=False for RGB only
settings = read(directory, "backend")
kin, body = calibrated_geometry(directory, env)
# Inside your adapter, after checking the active controller configuration:
if getattr(backend, "step_mode", "tcp") != settings["step_mode"]:
    raise ValueError("Adapter and station step modes differ")
backend.kin, backend.body = kin, body
backend.envelope = env
backend.table_z = env["table_z"]
backend.set_table_plane(plane(env))
for key in ("max_step_m", "max_step_deg", "body_floor_m", "min_arms_gap_m",
            "min_hand_cross_gap_m", "hand_surface_pad_m", "min_self_gap_m"):
    setattr(backend, key, settings[key])

# In snapshot(), provide flange transforms at the exposure times.
cameras = {
    "ego_camera": camera("ego_camera", views["ego_camera"]),
    "wrist_left": camera("wrist_left", views["wrist_left"], left_flange_pose),
    "wrist_right": camera("wrist_right", views["wrist_right"], right_flange_pose),
}
```

Use `kin.tcp(side, measured_radians)` and the same `body` for prediction and clearance. Your driver must apply the speed settings, wrist and joint limits, `passive_hand_joints`, `min_finger_clearance_m` and `refuse_finger_contact`. The assignments above only configure the harness side. Feed the fitted directory to [EgoDepth](../../we_robot/depth.py) if used. Pass only `embodiment` as the robot description to [build_episode](../../we_harness/runner.py).

**Next step.** [Check the views with motion disabled](../../docs/backend.md#check-the-views) before [running a catalog task](../../docs/backend.md#wire-a-trial-in-python).
