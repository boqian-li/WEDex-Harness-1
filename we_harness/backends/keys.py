"""A touch keyboard with a disappearing score, four notes and a two-hand chord."""
import wave

import mujoco as mj
import numpy as np


class Keyboard:
    names = ("red", "gold", "green", "blue")
    colors = ((.96,.16,.13), (1.,.71,.06), (.04,.75,.38), (.08,.36,.98))
    notes = (261.63, 329.63, 392., 523.25)
    black = (.085,.115,.16)
    task = (
        "Play the color score on the four large touch keys. Read the four small colored lights "
        "from left to right in the first head view. Remember them before playing. "
        "Touch the matching keys in order, using the left index finger for the two keys on your left "
        "and the right index finger for the two on your right. Lift after each note. "
        "Then play a chord on the two outside keys: keep one pressed while touching the other. "
        "Lift both fingers clear to finish. The score disappears at the first key touch. "
        "Each correct note lights a green indicator. A wrong note resets progress. "
        "All five indicators turn green when the chord registers."
    )

    tour = (
        " For this tool demonstration, first use scan_scene and measure_object to inspect a key, "
        "then locate each key from the head image. Save the score with note. "
        "Inspect the pointing posture with posture_sheet and use set_hand_shape for both hands. "
        "After the first note, use recall to check the original score. Use move_both for a coordinated "
        "move and move_palm for individual notes. Choose the poses and movements yourself."
    )

    def __init__(self, seed, table_z):
        self.top = table_z + .054
        rng = np.random.default_rng(seed)
        self.score = [1,3,0,2] if not seed else rng.permutation(4).tolist()
        x = .438 if not seed else rng.uniform(.426,.45)
        self.targets = {name: np.array([x, (.5*3-i)*.119, self.top]) for i,name in enumerate(self.names)}
        self.down = {}
        self.history = [(0, 0, False, ())]
        self.mistakes = 0
        self.hidden = False
        self.chord_ready = False

    def build(self, spec):
        def block(name, xyz, size, color, solid=True):
            spec.worldbody.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, size=size, pos=xyz,
                                    rgba=[*color,1], contype=1 if solid else 8, conaffinity=6 if solid else 0)
        x = self.targets["red"][0]
        block("keyboard", [x+.042,0,self.top-.039], [.136,.261,.015], self.black)
        for i,(name,pos) in enumerate(self.targets.items()):
            block(name,[x,pos[1],self.top-.012],[.072,.054,.012],self.colors[i])
        for i, note in enumerate(self.score):
            block(f"cue{i}",[x+.143,(1.5-i)*.052,self.top-.023],[.022,.019,.001],self.colors[note],False)
        for i in range(5):
            block(f"led{i}", [x-.083,(2-i)*.045,self.top-.023],[.008,.018,.001],(.5,.55,.63),False)

    def paint(self, m, state):
        _,stage,hidden,held = state
        for i,n in enumerate(self.score):
            m.geom(f"cue{i}").rgba[:3] = self.black if hidden else self.colors[n]
        for i in range(5):
            m.geom(f"led{i}").rgba[:3] = (.12,1.,.5) if stage > i else (.46,.51,.6)
        for i,name in enumerate(self.names):
            color = np.array(self.colors[i])
            m.geom(name).rgba[:3] = color*.52+.48 if i in held else color

    def update(self, b, contacts=()):
        """Debounce repeated blocked steps until the finger moves away."""
        before = (b.stage, self.hidden, tuple(self.down))
        for i, pair in list(self.down.items()):
            if mj.mj_geomDistance(b.m,b.d,*pair,.02,None) > .004:
                del self.down[i]
        if b.stage == 4 and not self.down:
            self.chord_ready = True
        for c in contacts:
            key, finger = sorted(c.geom, key=lambda g: b.m.geom_bodyid[g])
            name = b.m.geom(key).name
            if name not in self.names or c.pos[2] < self.top-.002:
                continue
            i = self.names.index(name)
            if i in self.down:
                continue
            self.hidden = True
            link = b.m.body(b.m.geom_bodyid[finger]).name
            side = "left" if i < 2 else "right"
            valid = link.startswith(side[0]+"_index_finger_")
            self.down[i] = (int(key), int(finger))
            if valid and b.stage < 4 and i == self.score[b.stage] and len(self.down) == 1:
                b.stage += 1
            elif valid and b.stage == 4 and self.chord_ready and i in (0,3):
                if set(self.down) == {0,3}:
                    b.stage = 5
            else:
                b.stage = 0
                self.chord_ready = False
                self.mistakes += 1
            b.events.append(dict(event="key", sample=len(b.trajectory), key=name, link=link,
                                 stage=b.stage, held=[self.names[k] for k in self.down]))
        if before != (b.stage, self.hidden, tuple(self.down)):
            self.history.append((len(b.trajectory), b.stage, self.hidden, tuple(self.down)))
            self.paint(b.m, self.history[-1])
            b._image_cache = None

    def finish(self, b):
        clear = all(b.d.body(s+"_index_finger_tip").xpos[2] > self.top+.01 for s in ("l","r"))
        return dict(score=[self.names[k] for k in self.score], mistakes=self.mistakes,
                    chord=b.stage == 5, released=not self.down and clear)

    def audio(self, path, events, frames):
        """Synthesize a short bell tone for each recorded strike."""
        rate = 24000
        samples = np.zeros(frames*(rate//25))
        for e in events:
            start = e["sample"]*(rate//100)
            segment = samples[start:start+rate]
            t = np.arange(len(segment))/rate
            phase = 2*np.pi*self.notes[self.names.index(e["key"])]*t
            segment += (.25*np.sin(phase)+.08*np.sin(phase*2.003)+.035*np.sin(phase*4.01))*(
                1-np.exp(-600*t))*np.exp(-5*t)
        with wave.open(str(path),"wb") as f:
            f.setparams((1,2,rate,0,"NONE",""))
            f.writeframes((np.clip(samples,-1,1)*32767).astype("<i2").tobytes())
