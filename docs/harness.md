# How the harness works

The model chooses tools; the harness checks the calls, runs them in order and shows the model what happened. In the scripted keyboard demo, run without `--model`, a [scripted player](../we_harness/keyboard_demo.py) takes the model's place, and both use the same [episode loop](../we_harness/loop.py).

![A decision starts with three views and the measured state. The model chooses up to six calls. An invalid batch is not executed. The harness records the results and either observes again or ends the episode.](media/episode.svg)

## One decision at the keyboard

Suppose the model wants to press the red key. In a single reply it can call `locate` to name a point on the key, `note` to save the melody and `move_palm` to bring its index fingertip to that point; the last call can refer to the point by its name. If the model wants to see the measured coordinates before it moves, it can stop after `locate` and move in the next decision.

1. **Observe.** The harness reads the head and wrist cameras, the hand joints and the wrist poses. With the full harness it also scans the scene once before the first decision; this scan does not use up a decision.
2. **Decide.** The model receives the task, the state, the images and the earlier results, and requests one to six tool calls. At most one call may move the robot. A preview (`dry_run`), where supported, counts as a call but does not move the robot.
3. **Validate.** Before anything runs, the harness checks the tool names, arguments and call order. If any call fails validation, the harness skips the entire batch and logs the error. Three invalid replies in a row end the episode.
4. **Run tools.** The [executor](../we_harness/actions.py) handles the calls in order. For a motion, it plans against the robot's limits and asks the [adapter](backend.md) to execute it. If the move is refused or stops early, the remaining calls are skipped, and the next observation shows where the hand actually stopped.

The model ends the episode with `done` or `give_up`, which must be the last call. A model can declare the task done even if it missed a key: in simulation the score comes from the recorded key contacts, and on hardware a judge scores the [task rubric](../tasks/README.md).

## What carries over between decisions

By default the [conversation](../we_harness/context.py) starts a new segment every three decisions. Decision four starts with the original task, a text log of the earlier calls and results, the latest memo and a new observation; earlier images and reasoning stay in the previous segment. With `recall`, the model can ask for an earlier view to be added to the next observation. Each `note` replaces the memo, which holds up to 2,000 characters.

## Time limits and interruptions

The [default preset](../configs/harness.v2.json) gives each episode 40 minutes and no fixed number of decisions. The clock counts observations, successful model requests and tool execution. At the deadline the harness discards any pending reply and starts no new calls; a motion already under way may finish.

A retryable request is attempted up to six times, including the first attempt. Failed attempts and the waits between retries share a separate 10-minute allowance per episode. If a provider cannot continue the conversation, the harness can rebuild it from the log, reusing the current observation, up to twice per episode. When either allowance runs out, the episode ends as an infrastructure failure. A latched safety stop or an operator interrupt also ends the episode.

## Inspect a run

Start with `system_prompt.txt` and `tools.json`, which show exactly what the adapter and the [preset](configuration.md) gave the model. Use the `decision` field in `turns.jsonl` to find the corresponding images in `frames/`. The opening scan, retries and errors can have their own rows. `trace.jsonl` holds the timings, and `result.json` gives the reason the episode ended. For scoring, see [simulation results and physical trials](metrics.md).
