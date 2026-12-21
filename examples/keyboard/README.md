# Keyboard recordings

One keyboard task, three runs and four clips. Each run starts from the benchmark reset pose. Each player reads the notes from the colored lights in the first head image. The lights go out at the first touch. The four notes and the two-handed chord together light all five indicators.

| Recording | Who chose the actions? | Turns | Tools used |
|---|---|---:|---:|
| [Script](script.mp4) | A local program reads colors, locates keys with depth and follows a fixed movement plan. No model requests. | 24 | 11 |
| [Astra 6.3 · Free play](astra63-free.mp4) | The model gets the task and picks its own strategy. | 14 | 4 |
| [Astra 6.3 · Tool tour](astra63-tour.mp4) | The task also asks the model to demonstrate specific tools. The model chooses its own poses and actions. | 18 | 10 |
| [Tool tour · Camera views](views.mp4) | The same 18 turns, one second each. The three camera images precede the tool calls shown below them. | | |

The three motion clips skip API waiting time. Each key contact generates a synthesized tone for playback. The model receives images, state and tool feedback. The camera montage is silent and was assembled separately from the saved frames.

All three runs finished without a wrong note. Counts refer to distinct tools called successfully in each recording, including `done`. They exclude the automatic opening scan. Each run had access to the same 15 tools. These examples illustrate the interface. The benchmark scores come from physical trials.

## Try it

Follow the [quick start](../../README.md#1-run-the-keyboard-demo) first. All three runs used [SAM](../../docs/assets.md#optional-segmentation). The script clip uses the [current assembly](../../docs/assets.md#robot-geometry). The two API runs were recorded with the earlier, reduced meshes. Use a fresh output directory each time.

**Script** · The [player](../../we_harness/keyboard_demo.py) detects colored regions in the first RGB image and passes pixel locations to `locate`. It uses the resulting named points for its movements.

```sh
uv run --locked python -m we_harness sim --segmentation sam2 --video --out outputs/script
```

**Free play** · Both API examples require your own [API credentials](../../docs/models.md) and incur charges. The model sees the three robot cameras. The external replay camera is for viewers.

```sh
uv run --locked python -m we_harness sim --segmentation sam2 --video \
  --model astra-6-3-high --max-decisions 42 --out outputs/free-sam
```

**Tool tour** · The [extra task text](../../we_harness/backends/keys.py) asks the model to inspect and locate keys, save and recall the score, look up and use a pointing posture, and coordinate both hands. The model gets no key coordinates or scripted trajectory. The scoring rules stay the same.

```sh
uv run --locked python -m we_harness sim --segmentation sam2 --video \
  --model astra-6-3-high --tool-tour --max-decisions 36 --out outputs/guided
```

The turn limits above match the recording sessions. Model decisions can vary. Omit `--segmentation sam2` to use rendered masks. Change the score and layout with `--seed 17`.

## What stopped the fingers?

The script and free-play model used `move_palm` with `until_blocked_mm=2` for all six touches. The tour used continuous paths with `stop_on_contact=true`. In both cases the adapter stops at the last clear sample. The [keyboard scorer](../../we_harness/backends/keys.py) checks the finger, key, order, overlap of the last two touches and final release.

The keyboard exercises arm motion and contact. Grasp closure has a separate [feedback test](../../tests/test_closing_feedback.py). See [how the adapter handles contact](../../docs/backend.md#approach-until-blocked).
