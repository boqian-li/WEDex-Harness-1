# Robot assets

Run from the repository root after `uv sync --locked`. The installer verifies SHA-256 digests, builds the two adapter meshes locally with Open Cascade, and installs [robot.urdf](../robot/robot.urdf) and the referenced files under `assets/local/`. Use the installed copy, `assets/local/robot.urdf`, so that the mesh paths resolve.

```sh
uv run --locked python scripts/download_assets.py
```

For SAM add `--sam2`. For SAM and the Linux x86-64 Wuji C SDK add `--all`. A repeat run checks existing files. If upgrading from an older assembly, move the old `assets/local` directory aside before installation. Keep custom descriptions and calibration in your own directory.

## Robot geometry

| Parts | Source |
|---|---|
| 16 arm meshes, stand and base | [Gento Marvin M6-S CCS-696 V4.0 with base and stand](https://drive.google.com/file/d/1yKoPUlVErqyaKnKDp0T8GjlkHOulh6AL/view) |
| 52 hand meshes | [Wuji Hand 2 at ae76e43](https://github.com/wuji-technology/wuji-description/tree/ae76e4303c179eb40ca737f271f9ec33c831063d/hand2/body) |
| Flange plate and direct adapter | [Adapter converter](../scripts/adapters.py) reads the Beta 1 plate from the five solids in the Wuji Hand 2 STEP assembly and the [direct adapter](https://github.com/wuji-technology/wuji-description/tree/ae76e4303c179eb40ca737f271f9ec33c831063d/hand/attachment/step) from the same revision. |
| Two wrist brackets, head mount and two head camera surfaces | Five [supplied meshes](../robot/mounts) from the experiment. Each wrist camera body uses the same 18 × 32 × 32 mm box as the physical robot description. |
| Joint frames, limits, inertial data and assembly | [Reference layout](../robot/robot.urdf) with the benchmark shoulder offsets of ±47 mm. The manufacturer's full assembly uses ±37 mm. |

The [manifest](../configs/downloads.lock.json) pins the files. The arm, hand and stand meshes match the experiment files byte for byte. The example uses the standard base in place of a height-adjusted base. Mount transforms remain in the benchmark frame. Adapter triangles differ from the earlier exports. In a two-way sampled surface check the largest distances were 0.027 mm for the flange and 0.198 mm for the direct adapter, rounded up. These figures describe the meshes only.

The [ten pad centres](../we_robot/hands/pad_centres.json) are fixed in fingertip coordinates in metres. [Simulation contact filters](../we_harness/backends/reference.py) exclude the fixed stand and head camera from robot contacts. For hardware, use the installed geometry, measured calibration and [station safeguards](backend.md#hardware-safety).

## Offline installation

With dependencies already installed, bring the two unmodified vendor archives to the machine. Save the [Gento ZIP](https://drive.google.com/file/d/1yKoPUlVErqyaKnKDp0T8GjlkHOulh6AL/view) as `arms.zip` and the [Wuji archive](https://codeload.github.com/wuji-technology/wuji-description/tar.gz/ae76e4303c179eb40ca737f271f9ec33c831063d) as `hands.tar.gz` under `assets/archives/`.

```sh
uv run --offline --locked python scripts/download_assets.py --archives assets/archives
```

### Verify kinematics

```sh
WEDEX_URDF="$PWD/assets/local/robot.urdf" uv run --locked python -m scripts.check_reference
```

This checks the assembly and all 2,620 fingertip positions across 524 posture keyframes against MuJoCo 3.17.0. For a fitted robot, use the [station geometry check](../configs/hardware-example/README.md#5-verify-before-integration). If you have the exact full reference assembly, set `WEDEX_URDF` to its URDF path. The checker then requires all 1,100 entries in [assets.lock.json](../configs/assets.lock.json), including 77 meshes, the URDF, the collision manifest and 1,021 convex parts. The kinematic check covers link positions. A physical setup also needs its own calibration, collision checks and controller validation.

## Optional hardware SDKs

The simulation runs without drivers. For a separate hardware adapter, the Wuji reference versions are [C SDK v2026.8.31](https://github.com/wuji-technology/wuji-sdk/releases/tag/v2026.8.31) and Python bindings 2026.7.21. Install only what your driver uses. The C command downloads the archive without executing it.

```sh
uv run --locked python scripts/assets.py wuji-c
uv pip install --python /path/to/driver/python 'wuji-sdk==2026.7.21'
```

The reference arm driver is based on Tianji SDK 1003_43, build 100343014. [This revision](https://github.com/cynthia-you/TJ_FX_ROBOT_CONTRL_SDK/tree/02440e886fb59095711eb9ec6dcbedd8be08922a) identifies the upstream source. Obtain the matching arm driver and CAD from the manufacturer. The public adapter interface lets you provide your own driver.

## Optional segmentation

The perception service uses [SAM 2.1 Hiera Small at ee5bba1](https://huggingface.co/facebook/sam2.1-hiera-small/tree/ee5bba1d82bb8749febdf90f45e84b687142ba03). Download the four pinned files, then use a separate environment for the service.

```sh
uv run --locked python scripts/download_assets.py --sam2
uv venv --python 3.12 .venv-perception
uv pip install --python .venv-perception/bin/python -r configs/perception-requirements.txt
uv run --locked python -m we_harness sim --segmentation sam2 --out outputs/sam
```

Simulation starts its own worker over standard input and output. Set `WEDEX_SAM_PYTHON` to use an existing environment. To run a standalone service for a hardware adapter, start `.venv-perception/bin/python -m we_harness.perception.sam_service` separately.

By default the server verifies the downloaded files before loading them locally. The simulation worker uses the pinned files in `assets/local/sam2/`. For the standalone service you can set `WE_SAM_MODEL` to a different trusted local model directory. Adapters can also provide their own segmentation functions matching [client.py](../we_harness/perception/client.py).
