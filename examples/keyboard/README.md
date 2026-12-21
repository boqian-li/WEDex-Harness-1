# Keyboard recordings

One keyboard task, three runs and four clips. Every run starts from the benchmark reset pose, and the player reads the notes from the colored lights in the first head image; the lights go out at the first touch. Playing the four notes and the two-handed chord lights all five indicators.

| Recording | Who chooses the actions | Decisions | Tools used |
|---|---|---:|---:|
| [Script](script.mp4) | A local program reads the colors, locates the keys with depth and follows a fixed movement plan. It makes no model requests. | 24 | 11 |
| [GPT-6.3 Astra · Free play](astra63-free.mp4) | The model gets the task and picks its own strategy. | 14 | 4 |
| [GPT-6.3 Astra · Tool tour](astra63-tour.mp4) | The task also asks the model to demonstrate specific tools; the model still chooses its own poses and actions. | 18 | 10 |
| [Tool tour · Camera views](views.mp4) | The same 18 decisions, one second each, with the three camera images above the tool calls that followed. | | |

The three robot clips skip the time spent waiting for the API, and each key contact plays a synthesized tone. The model itself receives only images, state and tool feedback. The camera montage is silent and was assembled separately from the saved frames.

All three runs finished without a wrong note. Tools used counts the distinct tools called successfully in each run, including `done` but not the automatic opening scan. All three runs had the same 15 tools available. The recordings show how the interface works; the benchmark results come from the physical trials.

## Try it

Follow the [quick start](../../README.md#1-run-the-keyboard-demo) first. All three runs used [SAM](../../docs/assets.md#optional-segmentation). The script clip uses the [current assembly](../../docs/assets.md#robot-geometry), while the two API runs were recorded with the earlier, reduced meshes. Use a new output directory for each run.

**Script** · The [player](../../we_harness/keyboard_demo.py) detects colored regions in the first RGB image and passes their pixel locations to `locate`, then moves using the named points that come back.

```sh
uv run --locked python -m we_harness sim --segmentation sam2 --video --out outputs/script
```

**Free play** · Both API examples need your own [API credentials](../../docs/models.md) and are billed. The model sees the three robot cameras; the external replay camera is only for viewers.

```sh
uv run --locked python -m we_harness sim --segmentation sam2 --video \
  --model astra-6-3-high --max-decisions 42 --out outputs/free-sam
```

**Tool tour** · The [extra task text](../../we_harness/backends/keys.py) asks the model to inspect and locate keys, save and recall the melody, look up and use a pointing posture, and coordinate both hands. The model gets no key coordinates or scripted trajectory, and the scoring rules are unchanged.

```sh
uv run --locked python -m we_harness sim --segmentation sam2 --video \
  --model astra-6-3-high --tool-tour --max-decisions 36 --out outputs/guided
```

The decision limits above match the recorded sessions, though a model's decisions vary from run to run. Leave out `--segmentation sam2` to use rendered masks, and add `--seed 17` to change the melody and the layout.

## What stopped the fingers?

The script and the free-play model used `move_palm` with `until_blocked_mm=2` for all six touches, and the tour used continuous paths with `stop_on_contact=true`. Either way, the adapter stops at the last clear sample. The [keyboard scorer](../../we_harness/backends/keys.py) checks the finger, the key, the order, the overlap of the last two touches and the final release.

The keyboard tests arm motion and contact; grasp closing is covered by a separate [feedback test](../../tests/test_closing_feedback.py). See also [how the adapter handles contact](../../docs/backend.md#approach-until-blocked).
