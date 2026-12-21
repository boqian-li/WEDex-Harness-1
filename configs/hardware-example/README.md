# Set up a physical robot

**Only running the keyboard demo?** You don't need this guide; go to the [simulation quick start](../../README.md#1-run-the-keyboard-demo). MuJoCo provides the poses, table and camera geometry. Leave `WEDEX_URDF` unset in the shell where you run the demo.

The tools in this guide read recorded data and write a fitted description for a robot with the reference layout. You bring your own hand–eye calibration and hardware adapter. None of the commands connects to a controller. Record the data under your site's approved procedures, with an operator at the emergency stop whenever the robot moves.

Start with the [interface choices](../../docs/backend.md#integration-order). Steps 1–5 run offline: keep the original inputs in `local/input/` and write the results to `local/fitted/`. Step 6 shows how your adapter loads them.

## 1. Prepare a private input directory

Start at the repository root after [installing the reference assets](../../docs/assets.md).

```sh
umask 077
mkdir -p local
mkdir local/input && cp configs/hardware-example/*.json local/input/
```

Keep the input files, images and results on your own machine. When importing an existing envelope, copy the fields listed in the template, leave out comments, and use `"table_plane": null` for a level table with a measured `table_z`. Paths in [measurements.json](measurements.json) are relative to the input directory. Use meters, seconds and degrees (for recorded joint angles), with coordinates in the robot base frame (x forward, y left, z up). Record the measured angles at the time of exposure, before any kinematic correction.

| Input | What to supply |
|---|---|
| [robot.json](robot.json) | Check the arm and hand descriptions, joint bounds, elbow limit, wrist coupling, planning margins and gloves, and fill in `rules.note`. The model sees these facts, so leave out identifiers and connection details. |
| [cameras.json](cameras.json) | For each RGB stream, enter the resolution, frame rate, 3×3 pixel matrix `K` and five OpenCV distortion coefficients in the order k1, k2, p1, p2, k3. Import `T_world_optical` for the fixed head camera and `T_flange_optical` for each wrist camera. |
| [ego_depth.json](ego_depth.json) | For the depth tools, use rectified pinhole depth with its own intrinsics, five zero distortion coefficients, the model name, frame rate and meters per raw unit. The depth-to-head-RGB transform takes nine rotation entries in **column-major** order and a translation in meters. Leave the correction factor blank; the fit fills it in. |
| [envelope.json](envelope.json) | Enter the site's approved XYZ workspace bounds, and review every floor, separation, speed, start-jump and tracking limit. Leave both table fields blank when measuring a new table. The lower Z bound must be at or above the measured reference height. |
| [backend.json](backend.json) | Review the step mode, translation and rotation increments, requested speeds, body clearance, hand padding, and cross-arm and finger clearances. List the passive hand joint indices for each side, counting from zero. |
| [measurements.json](measurements.json) | Enter the seven hand–eye joint offsets per arm (degrees) from your existing calibration, the compressed glove thickness at contact (mm) and the observations described below. Use seven zeros only if your calibration has no joint offsets. |

`T_A_B` maps points from frame B to frame A, written as four rows of four numbers ending in `[0,0,0,1]`. Optical axes point right, down and forward. Supply the original camera intrinsics for the recorded resolution, crop and distortion model.

### Hand measurements

The reference robot wears knit gloves; describe your own setup in `hands.gloves` in `robot.json`. Use `hands.measured` for observations about your robot, such as how closely the fingers follow commands. Replace the examples with your observations or use `[]` until you have them. Both fields go into the model's prompt.

For calibration, set `glove_mm` in `measurements.json` to the compressed glove thickness at contact (2 mm in the example). The example in `hands.measured` gives an 8 mm offset from the fingertip reference point to the glove pad, including the finger geometry. The silhouette fitter expects dark gloves against a light background.

### Reference defaults

The example requests 0.01 m/s at the TCP, 10°/s at the arm joints in joint mode and 30°/s at the fingers. Map `joint_speed_deg_s` to your motion controller and check it against the approved joint speed limits. Each Cartesian step allows up to 30 mm and 10°. The controller envelope has its own speed limits. By default, finger self-contact is reported but not refused.

The benchmark uses a fingertip floor of −15 mm relative to the estimated table plane, a floor of 10 mm for the wrist camera optical centers and a minimum distance of 10 mm between the tracked points (TCP and fingertips) of the two hands. The negative floor allows for error in the estimated fingertip height; it is never a target depth. The hardware adapter must also check the full housing, mounts and hand geometry. Verify these limits against your calibration and controller before enabling motion.

The default `joint` mode needs a complete [JointPaths implementation](../../docs/backend.md#joint-mode). For a basic Cartesian adapter, use [the TCP example](../backend-tcp.json) as your local `backend.json`; it leaves out `move_both` and `set_arm_joints`. Also review the [planning settings](../../docs/configuration.md#joint-planning). Your adapter must implement the controller limits, passive joints, fault handling and emergency stops; editing these files does not configure the controller.

## 2. Fit the table and depth

Measure five placements in this order: center, far, left, right and center again. Provide them in one of three ways.

- Enter five `[x,y,z]` points on the actual tabletop, in base coordinates, in `table_points_m`.
- Leave that array empty and add a `boards` array with five entries such as `{"image":"centre.png","inner_corners":[9,6],"square_m":0.03,"thickness_m":0.009}`. Give the inner corners as columns, then rows, along with the measured square pitch and the height to the printed face.
- For another kind of board, each entry can instead contain `xy_m` and `uv_px` arrays of matching planar points and detected pixels, plus `thickness_m`. Center the board coordinates on its printed face.

With the board removed and the table clear, save raw depth images as 2D NumPy `uint16` arrays and list their `.npy` paths in `depth_frames`, for example `["clear-1.npy","clear-2.npy"]`. Use the device's original Z16 samples.

```sh
uv run --locked python -m we_robot.commissioning surface local/input local/fitted
```

Start each calibration with a new output path. The surface command creates `local/fitted`; use the same directory for the `mount`, `arms` and `overlay` commands and the final check. Review `surface.json`, `envelope.json` and `ego_depth.json`. The plane is `z0 + slope_x*x + slope_y*y`. The reference height follows the highest measurement or workspace corner, rounded to millimeters. When an old height is replaced, the lower Z bound moves with it to keep the previous margin; review that bound again before use.

For a robot without depth, add `--no-depth` to the surface command and to the final check, and select a no-depth harness preset.

## 3. Fit both hand mounts

Record several hand shapes in each wrist camera against a light background; the fitter expects dark gloves. Under each side in `measurements.json`, add a `wrist` array of records with `image` and `hand_deg`. Each hand vector has 20 entries in [Hand.names](../../we_robot/kinematics.py) order, from thumb to little finger.

```sh
WEDEX_URDF="$PWD/assets/local/robot.urdf" uv run --locked python -m we_robot.commissioning mount local/input local/fitted
```

The fitter estimates a translation for each pose, then aligns the whole glove silhouette along the two hand-base axes it can observe. It needs three distinct shapes that agree; the component along the finger axis is diagnostic only. Check the per-shape results and overlap in `mount.json`. The local `robot.urdf` includes the accepted offsets once and refers to the installed meshes by absolute path. Always start from the original assembly.

## 4. Fit joint zeros and gravity compensation

For each side, fill in three arrays. Each entry has `arm_deg` (J1 to J7) and `hand_deg` (20 measured angles).

| Array | Recorded observations |
|---|---|
| `poses` | At least six distinct poses in the air, each with an `image` from the head camera. Vary the reach and the elbow angle, and keep the whole hand visible against a light background. |
| `touches` | Four or more stationary index-finger contacts at different places on the measured table. |
| `validation` | At least two more contacts at separate places. These check the fit and decide whether to include J5. |

```sh
uv run --locked python -m we_robot.commissioning arms local/input local/fitted
```

The solver aligns the projected hand silhouettes and fits the contact heights to the local plane. It estimates residual zero offsets for J1–J4 and adds J5 in a second pass if needed. J2, J4 and J6 also get a gravity term in radians per N·m. The forward model adds the original offsets and the residuals to the measured angles, evaluates the gravity torque at those angles and adds compliance times torque. Apply this correction once, in the geometry, and keep actuator targets in the controller's convention.

Review `correction.json` for the image error, the touch residuals relative to `glove_mm` and the selected stage. Every fitting and validation contact must be within 4 mm. Poor silhouettes or inconsistent touches need review. For independent acceptance, use fresh observations that were used neither for fitting nor for selection.

## 5. Verify before integration

Add synchronized frames to `overlays`. Each record has the image paths `ego_camera`, `wrist_left` and `wrist_right`, and two objects, `left` and `right`, each with `arm_deg` and `hand_deg`.

```sh
uv run --locked python -m we_robot.commissioning overlay local/input local/fitted
WEDEX_URDF="$PWD/local/fitted/robot.urdf" uv run --locked python -m examples.station local/fitted --geometry
```

Inspect the three PNGs in each `overlay-*` directory; gold marks the left side and blue the right. Compare both arms and hands in the head view, and each hand in its wrist view. The overlay draws projected surfaces, including hidden points. Before authorizing a run, check independent contacts, controller limits, stopping behavior and recovery under your site's procedures.

## 6. Use the fitted geometry in your adapter

Start the hardware process with `WEDEX_URDF` set to the fitted file **before importing the harness**, and load one station per process.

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

Use `kin.tcp(side, measured_radians)` and the same `body` for both prediction and clearance. Your driver must apply the speed settings, wrist and joint limits, `passive_hand_joints`, `min_finger_clearance_m` and `refuse_finger_contact`; the assignments above configure only the harness side. If you use [EgoDepth](../../we_robot/depth.py), give it the fitted directory. Pass only `embodiment` to [build_episode](../../we_harness/runner.py) as the robot description.

**Next:** [check the views with motion disabled](../../docs/backend.md#check-the-views), then [run a catalog task](../../docs/backend.md#wire-a-trial-in-python).
