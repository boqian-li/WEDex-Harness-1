"""Dual-arm simulation backend. Kinematic IK and MuJoCo mesh contacts, no hardware."""
import json

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from we_harness import HARNESS_ROOT
from we_robot.depth import EgoDepth
from we_harness.types import Image
from we_robot.kinematics import ArmFK, FLANGE_TO_TCP, Hand, URDF
from we_robot.body import shared
from we_robot.hands.library import PostureLibrary
from .joints import SimJoints
from .keys import Keyboard
from .base import Backend, Camera, SIDES, Snapshot

CONFIG = HARNESS_ROOT / "configs/simulation.json"
RESET_PATH = HARNESS_ROOT / "configs/reset.json"


def camera(body, name, pos, look, up, fovy):
    z = np.subtract(pos, look)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    rot = Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z)))
    body.add_camera(name=name, pos=pos, quat=np.roll(rot.as_quat(), 1), fovy=fovy)


class RenderedDepth(EgoDepth):
    """Use the same point projection and measurement code with aligned virtual depth."""
    def __init__(self, cam, metres):
        self.K = cam.K
        self.w, self.h = cam.width, cam.height
        self.T_world_colour = cam.T_world_optical
        self.T_colour_depth = np.eye(4)
        self.robot_points = self.robot_groups = None
        self._depth = metres

    def grab(self):
        return self._depth


def load_scene(path=CONFIG):
    cfg = json.loads(path.read_text())
    if type(cfg["table_z_m"]) not in (float, int) or not np.isfinite(cfg["table_z_m"]):
        raise ValueError("Invalid table_z_m")
    workspace = cfg["arms"]["workspace_box_m"]
    bounds = np.asarray([workspace["min"], workspace["max"]])
    if (bounds.shape != (2, 3) or bounds.dtype.kind not in "iuf" or not np.isfinite(bounds).all()
            or np.any(bounds[0] >= bounds[1])):
        raise ValueError("Invalid workspace_box_m")
    cameras = cfg["cameras"]
    if set(cameras) != {"ego_camera", "wrist_left", "wrist_right"}:
        raise ValueError("Expected head and two wrist cameras")
    for name, view in cameras.items():
        if (not all(type(view[k]) is int and view[k] > 0 for k in ("width", "height"))
                or type(view["vertical_fov_deg"]) not in (float, int)
                or not 0 < view["vertical_fov_deg"] < 180
                or type(view["optical_offset_m"]) not in (float, int)
                or not np.isfinite(view["optical_offset_m"])):
            raise ValueError(f"Invalid simulated camera {name}")
    return cfg


def scene(config, keys):
    table = config["table_z_m"]
    cameras = config["cameras"]
    spec = mj.MjSpec.from_file(str(URDF))
    spec.compiler.fusestatic = False
    world = spec.worldbody
    world.add_light(pos=[.8, -.9, 2.4], dir=[-.3, .6, -1], diffuse=[.38,.37,.36], ambient=[.18,.18,.19],
                    specular=[.12,.12,.12], castshadow=True)
    world.add_light(pos=[.3, 1.1, 1.9], dir=[0, -.8, -1], diffuse=[.15,.16,.19], castshadow=False)
    world.add_geom(name="backdrop", type=mj.mjtGeom.mjGEOM_BOX, size=[.01, 4, 4],
                   pos=[-.68, 0, 1.], rgba=[.33,.41,.49,1], contype=8, conaffinity=0)
    world.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_BOX, size=[3., 4, .02],
                   pos=[0, 0, .25], rgba=[.31,.38,.44,1], contype=8, conaffinity=0)
    world.add_geom(name="table", type=mj.mjtGeom.mjGEOM_BOX, size=[.38, .62, .025],
                   pos=[.46, 0, table-.025], rgba=[.67, .71, .72, 1], contype=1, conaffinity=6)
    def sensor(name, link, up):
        view = cameras[name]
        offset = view["optical_offset_m"]
        camera(spec.body(link), name, [offset, 0, 0], [offset+1., 0, 0], up, view["vertical_fov_deg"])

    sensor("ego_camera", "top_camera", [0., 0., 1.])
    camera(world, "overview", [1.51, -.37, 1.38], [.21, 0, 1.047], [0., 0., 1.], 37)
    for side in SIDES:
        sensor("wrist_"+side, "wrist_camera_"+side, [0., 1. if side == "right" else -1., 0.])
    keys.build(spec)
    camera(world, "keyboard_view", [.116,-.045,1.49], [.439,0,table+.035], [1.,0.,0.], 38)
    for side in SIDES:
        spec.body("wrist_camera_"+side).add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[.006,0,0],
                                                 pos=[-.004,0,0], rgba=[.025,.04,.05,1],
                                                 contype=8, conaffinity=0)
    m = spec.compile()
    m.vis.global_.offwidth = max(1280, *(c["width"] for c in cameras.values()))
    m.vis.global_.offheight = max(720, *(c["height"] for c in cameras.values()))
    for i in range(m.ngeom):
        if m.geom_bodyid[i] == 0:
            continue
        link = m.body(m.geom_bodyid[i]).name
        if m.geom_type[i] == mj.mjtGeom.mjGEOM_SPHERE:
            continue
        if link in ("Link_Base", "Link_Stand", "Base_L", "Base_R", "top_camera", "top_camera_mount"):
            m.geom_contype[i], m.geom_conaffinity[i] = 8, 0
            m.geom_rgba[i] = [.24,.30,.37,1]
            if link == "top_camera":
                m.geom_rgba[i] = [.07,.09,.12,1] if m.geom_pos[i,0] > -.006 else [.82,.86,.89,1]
            continue
        left = link.startswith("l_") or link.endswith(("_L", "_left"))
        m.geom_contype[i], m.geom_conaffinity[i] = (2, 5) if left else (4, 3)
        m.geom_rgba[i] = [.40,.46,.52,1] if link.startswith(("l_", "r_", "wrist_")) else [.79,.84,.88,1]
    # MuJoCo also uses aggregate body masks in broad-phase collision detection.
    for i in range(1, m.nbody):
        ids = m.geom_bodyid == i
        m.body_contype[i] = np.bitwise_or.reduce(m.geom_contype[ids])
        m.body_conaffinity[i] = np.bitwise_or.reduce(m.geom_conaffinity[ids])
    return m


class ReferenceRobot(SimJoints, Backend):
    name = "mujoco-m6s-wuji"

    def __init__(self, *, seed=0, segmentation="render",
                 scene_config=CONFIG, reset_config=RESET_PATH):
        self.embodiment = load_scene(scene_config)
        self.configure_planning(self.embodiment["arms"]["planning"])
        self.reset_config = reset = json.loads(reset_config.read_text())
        for side in SIDES:
            q = np.asarray(reset["arm_deg"][side], dtype=float)
            low, high = self.arm_joint_limits_deg(side)
            if q.shape != (7,) or not np.isfinite(q).all() or np.any(q < low) or np.any(q > high):
                raise ValueError(f"Invalid {side} reset angles")
        self.table_z = self.embodiment["table_z_m"]
        workspace = self.embodiment["arms"]["workspace_box_m"]
        rules = self.embodiment["rules"]
        self.envelope = dict(table_z=self.table_z, min_hand_gap_m=rules["hands_min_gap_m"],
                             box_min=workspace["min"], box_max=workspace["max"],
                             tip_floor_m=rules["fingertip_min_height_over_table_m"],
                             housing_floor_m=rules["wrist_camera_min_height_over_table_m"])
        self.views = self.embodiment["cameras"]
        self.segmentation = segmentation
        from scripts.download_assets import LOCAL, verify_robot
        if URDF != (LOCAL / "robot.urdf").resolve() or not URDF.exists():
            raise ValueError("Use the assembled example URDF. Run python scripts/download_assets.py first.")
        verify_robot(LOCAL)
        self.seed = seed
        self.keys = Keyboard(seed, self.table_z)
        self.targets = self.keys.targets
        self.m = scene(self.embodiment, self.keys)
        self.trial = mj.MjData(self.m)
        self._depth_cache = self._image_cache = None
        self._labels = {}
        self.depth_sink = None
        self.depth_count = 0
        self.d = mj.MjData(self.m)
        labels = {"ego_camera": "fixed head camera", "wrist_left": "left wrist camera",
                  "wrist_right": "right wrist camera"}
        self.embodiment["cameras"] = {
            n: f"{v['width']}x{v['height']} {labels[n]}" for n, v in self.views.items()
        }
        note = "Kinematic simulation. Mesh contact stops motion."
        mode = "SAM 2.1 on RGB" if segmentation == "sam2" else "rendered object masks"
        extra = self.embodiment["rules"].get("note", "")
        self.embodiment["rules"]["note"] = f"{note} No force sensing. {extra}".strip().rstrip(".")
        self.perception_note = f"Rendered depth and {mode}"
        self.body = shared()
        fk = ArmFK()
        self.kin = fk
        self.arms, self.fingers = {}, {}
        library = PostureLibrary.load()
        for side in SIDES:
            def indices(names):
                return [int(self.m.joint(n).qposadr[0]) for n in names]
            self.arms[side] = indices([f"Joint{k}_{side[0].upper()}" for k in range(1,8)])
            self.fingers[side] = indices(Hand(side).names)
            self.d.qpos[self.arms[side]] = np.radians(reset["arm_deg"][side])
            self.d.qpos[self.fingers[side]] = np.radians(library.joints_deg(side, reset["posture"]))
        mj.mj_forward(self.m, self.d)
        if self.blocking_contacts(self.d):
            raise RuntimeError("Initial pose has contact")
        self.home = self.d.qpos.copy()
        self.command = self.home.copy()
        self.renderers = {}
        self.sam = None
        self.events = []
        if segmentation == "sam2":
            from we_harness.perception.local import SamWorker
            try:
                self.sam = SamWorker()
            except Exception:
                self.close()
                raise
            self.segment = self.sam.segment
            self.segment_many = self.sam.segment_many
        self.stage = 0
        self.touches = []
        self.trajectory = [self.d.qpos.copy()] * 36

    def blocking_contacts(self, data):
        return list(data.contact)

    def _camera(self, name):
        i = self.m.camera(name).id
        width, height = self.views[name]["width"], self.views[name]["height"]
        f = height/2 / np.tan(np.deg2rad(self.m.cam_fovy[i]) / 2)
        k = np.array([[f, 0., (width-1)/2], [0., f, (height-1)/2], [0., 0., 1.]])
        pose = np.eye(4)
        pose[:3, 3] = self.d.cam_xpos[i]
        pose[:3, :3] = self.d.cam_xmat[i].reshape(3, 3) @ np.diag([1, -1, -1])
        return Camera(name, k, np.zeros(5), width, height, pose)

    def _renderer(self, width, height):
        if (width, height) not in self.renderers:
            self.renderers[width, height] = mj.Renderer(self.m, height, width)
        return self.renderers[width, height]

    def _render(self, name, mode):
        r = self._renderer(self.views[name]["width"], self.views[name]["height"])
        r.update_scene(self.d, camera=name)
        if mode == "depth":
            r.enable_depth_rendering()
        elif mode == "labels":
            r.enable_segmentation_rendering()
        try:
            return r.render().copy()
        finally:
            r.disable_depth_rendering()
            r.disable_segmentation_rendering()

    def _images(self, cams):
        pose = self.d.qpos.tobytes()
        if self._image_cache is None or self._image_cache[0] != pose:
            images = []
            self._labels.clear()
            for name in cams:
                rgb = self._render(name, "rgb")
                jpeg = cv2.imencode(".jpg", rgb[:,:,::-1])[1].tobytes()
                self._labels[jpeg] = name
                images.append(Image(name, jpeg, cams[name].width, cams[name].height))
            self._image_cache = pose, images
        return list(self._image_cache[1])

    def _ids(self, name):
        lab = self._render(name, "labels")
        return np.where(lab[:,:,1] == int(mj.mjtObj.mjOBJ_GEOM), lab[:,:,0], -1)

    def ego_depth(self):
        pose = self.d.qpos.tobytes()
        if self._depth_cache is None or self._depth_cache[0] != pose:
            z = self._render("ego_camera", "depth")
            ids = self._ids("ego_camera")
            surfaces = ("table", "keyboard", *self.keys.names)
            visible = np.isin(ids, [self.m.geom(n).id for n in surfaces])
            if self.depth_sink:
                self.depth_sink.mkdir(parents=True, exist_ok=True)
                self.depth_count += 1
                np.save(self.depth_sink / f"{self.depth_count:04d}.npy", z)
            z[~visible] = 0
            self._depth_cache = pose, RenderedDepth(self._camera("ego_camera"), z), ids
        return self._depth_cache[1]

    def segment_many(self, jpeg, points):
        name = self._labels[jpeg]
        if name == "ego_camera":
            self.ego_depth()
            labels = self._depth_cache[2]
        else:
            labels = self._ids(name)
        objects = {self.m.geom(s).id for s in self.keys.names}
        masks = []
        for u, v in points:
            x, y = round(u), round(v)
            idx = labels[y,x] if 0 <= x < labels.shape[1] and 0 <= y < labels.shape[0] else -1
            masks.append(labels == idx if idx in objects else np.zeros_like(labels, dtype=bool))
        return {"masks": masks, "scores": [float(m.any()) for m in masks], "seconds": 0.}

    def segment(self, jpeg, points):
        result = self.segment_many(jpeg, points)
        mask = np.logical_or.reduce(result["masks"])
        return {"masks": [mask]*3, "scores": [float(mask.any())]*3,
                "areas": [int(mask.sum())]*3, "seconds": 0.}

    def robot_points(self, stride=3):
        self.body._set({s:self.arm_joints(s) for s in SIDES}, self._hands())
        return np.vstack([self.body._world(n)[::stride] for n, part in self.body.bodies.items()
                          if part["side"] in SIDES])

    def _tcp(self, data, side):
        b = data.body(ArmFK.arm_link(side))
        return b.xpos + b.xmat.reshape(3,3) @ FLANGE_TO_TCP

    def snapshot(self, with_images=True):
        cams = {n: self._camera(n) for n in ("ego_camera", "wrist_left", "wrist_right")}
        arms = {s:self.arm_joints(s) for s in SIDES}
        hands = self._hands()
        info = {"table_plane": self.table_plane,
                "arm_joints_deg": {s: np.degrees(q).round(1).tolist() for s,q in arms.items()},
                "limit_hints": {s: self.limit_hints(s) for s in SIDES},
                "near_joint_limits": {s: self.near_joint_limits(s) for s in SIDES}}
        if with_images:
            low = self.body.lowest(arms, hands)
            info["lowest_part"] = {
                s: {"part": item["part"], "over_table_m": float(item["z"]-self.table_z),
                    "finger_part": item["finger"][0], "finger_over_table_m": float(item["finger"][1]-self.table_z)}
                for s,item in low.items()}
            gap, a, b = self.body.arms_gap(arms,hands)
            info["arms_gap"] = {"m": round(float(gap),4), "left_part": a, "right_part": b}
        return Snapshot(self.d.time, {s: self._tcp(self.d,s) for s in SIDES},
                        {s:self.d.body(ArmFK.arm_link(s)).xquat.copy() for s in SIDES},
                        {s:np.degrees(hands[s]) for s in SIDES}, cams,
                        self._images(cams) if with_images else [], self.table_z, extra=info)

    def close(self):
        if self.sam:
            self.sam.close()
            self.sam = None
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()

    def video(self, path):
        """Render measured poses at 25 fps. Requires an OpenGL context and FFmpeg."""
        import subprocess

        cmd = ["ffmpeg", "-nostdin", "-n", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x720", "-r", "25", "-i", "-", "-vcodec", "libx264", "-threads", "1",
               "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        sound = path.with_suffix(".wav")
        self.keys.audio(sound, self.events, (len(self.trajectory)+43)//4)
        cmd[cmd.index("-vcodec"):cmd.index("-vcodec")] = ["-i",str(sound),"-c:a","aac"]
        frame = 0
        replay = mj.MjData(self.m)
        renderer = self._renderer(1280, 720)
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i, q in enumerate((self.trajectory + [self.trajectory[-1]] * 40)[::4]):
                replay.qpos[:] = q
                mj.mj_forward(self.m, replay)
                view = "overview"
                while frame+1 < len(self.keys.history) and self.keys.history[frame+1][0] <= i*4:
                    frame += 1
                self.keys.paint(self.m, self.keys.history[frame])
                if self.events and self.events[0]["sample"]-75 <= i*4 <= self.events[-1]["sample"]+58:
                    view = "keyboard_view"
                renderer.update_scene(replay, camera=view)
                proc.stdin.write(renderer.render().tobytes())
        if proc.returncode:
            raise RuntimeError("FFmpeg failed to encode the recording")
