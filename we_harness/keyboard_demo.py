"""Read the first RGB image, then play using only public harness calls."""
import cv2
import numpy as np

from .providers.scripted import Scripted
from .tools import toolset


def read_score(jpeg):
    """Find the large pads and smaller score lights in this four-color fixture."""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h,s,v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    # At a fixed vertical field of view, projected areas scale with height squared.
    area_scale = (image.shape[0] / 480.)**2
    pixels, lights = {}, []
    for name, hue in (("red",0), ("gold",21), ("green",74), ("blue",110)):
        mask = (np.abs((h.astype(int)-hue+90)%180-90) < 11) & (s > 130) & (v > 90)
        stats = cv2.connectedComponentsWithStats(mask.astype("uint8"))[2][1:]
        parts = sorted((tuple(map(int, row)) for row in stats if row[-1] > 100 * area_scale),
                       key=lambda row: row[-1], reverse=True)
        if len(parts) < 2 or parts[0][-1] < 2000 * area_scale or parts[1][-1] > 1000 * area_scale:
            raise ValueError(f"Missing key or score light for {name}")
        x,y,w,height,_ = parts[0]
        pixels[name] = [x+w//2,y+height//2]
        lights.append((parts[1][0],name))
    return pixels, [name for _, name in sorted(lights)]


def play():
    def decide(messages):
        nonlocal script
        parts = messages[-1]["parts"]
        if script is None:
            first = next(i for i in parts if i.get("camera") == "ego_camera")
            script = plan(*read_score(first["jpeg"]))
        if any(i.get("is_error") for i in parts) or not script:
            return "give_up", {"reason": "Keyboard demo stopped after a failed tool call."}
        return script.pop(0)
    script = None
    return Scripted(decide, max_output_tokens=32000)


def prepare_arms():
    """Move from the benchmark reset pose to a downward working orientation."""
    left = [124., 67.5, -109.67, -108.44, -5.812, -40.232, -33.]
    right = [x * sign for x, sign in zip(left, [-1, 1, -1, 1, -1, 1, -1])]
    return [("set_arm_joints", dict(hand=side, joints_deg=q, relative=False, assume=[], dry_run=False))
            for side, q in (("left", left), ("right", right))]


def plan(pixels, sequence):
    names = sorted(pixels, key=lambda name: pixels[name][0])
    specs = {t["name"]: t["input_schema"] for t in toolset("multifinger")}
    script = [[("scan_scene", {}), ("measure_object", dict(name="first", camera="ego_camera",
               pixels=[pixels[sequence[0]]], object_id=0, points=[], candidate=0)),
               ("posture_sheet", dict(posture="point"))],
              [("locate", dict(name=name, views=[dict(camera="ego_camera", pixel=uv)], plane=None))
               for name,uv in pixels.items()] + [("note", dict(text="Play " + ", ".join(sequence)
                                                       + ", then the outside chord."))]]
    script.extend(prepare_arms())
    for side in ("left", "right"):
        script.append(("set_hand_shape", dict(hand=side, posture="point", value=0, assume=[], dry_run=False)))

    def target(i):
        return dict(to_point=names[i], by=[0., 0., .034])

    def both(left, right):
        def part(i):
            fields = specs["move_both"]["properties"]["left"]["required"]
            return {**dict.fromkeys(fields), "reference":"index_tip", **target(i)}
        return ("move_both", dict(left=part(left),right=part(right),assume=[],stop_on_contact=False,
                                  allow_arm_swing=None,dry_run=False))

    def palm(i, **kw):
        args = dict.fromkeys(specs["move_palm"]["required"])
        args.update(hand="left" if i<2 else "right", reference="index_tip",
                    assume=[],stop_on_contact=False,dry_run=False,**kw)
        return "move_palm",args

    def hit(i):
        return palm(i,by=[0,0,-.048],until_blocked_mm=2.)

    for n,name in enumerate(sequence):
        i = names.index(name)
        if n == 1:
            script.append(("recall",dict(decision=1,cameras=["ego_camera"])))
        script.extend([palm(i,**target(i)), hit(i), palm(i,by=[0,0,.048])])
    script.extend([both(0,3), hit(0), hit(3), both(0,3), ("done",dict(claim="Played the melody and chord."))])
    return script
