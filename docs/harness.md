# How the harness works

The model chooses tools. The harness checks the calls, runs them in order and shows the model what happened. The [keyboard script](../we_harness/keyboard_demo.py) takes the model’s place in the first demo. Both use the same [episode loop](../we_harness/loop.py).

![A turn starts with three views and measured state. The model chooses up to six calls. Invalid batches skip execution. The harness records the results and either observes again or ends the episode.](media/episode.svg)

## One turn at the keyboard

Suppose the model wants to press the red key. It can call `locate` to name a point on the key, `note` to remember the melody and `move_palm` to bring its index fingertip to that point. It sends all three calls together. The last call can refer to the point by name. To see the measured coordinates before choosing a move, the model can wait until the next turn.

1. **Observe.** The harness reads the head and wrist cameras, hand joints and wrist poses. The full harness also scans the scene before the first decision. That scan uses no model turn.
2. **Decide.** The model gets the task, state, images and earlier results. It requests one to six tools. At most one call may move the robot. A supported preview (`dry_run`) uses a call but makes no motion.
3. **Validate.** The harness checks tool names, arguments and call order before executing anything. If one call fails validation, none of the calls run and the error goes into the log. Three consecutive invalid replies end the episode.
4. **Run tools.** The [executor](../we_harness/actions.py) handles each request in turn. For motion it plans against the robot’s limits and asks the [adapter](backend.md) to execute. If the move is refused or stops early, the harness skips the remaining calls. The next observation shows where the hand actually stopped.

The model can finish with `done` or `give_up`. Either must be the last call. A model can claim success even if it missed a key. The simulator scores the sequence from contact events. On hardware, a judge scores the [task rubric](../tasks/README.md).

## What carries over

By default, the [conversation](../we_harness/context.py) starts a fresh segment every three decisions. Decision four gets the original task, a text log of earlier calls and results, the latest memo and a new observation. Earlier images and reasoning stay in the previous segment. The model can use `recall` to request an earlier view for the next observation. Each `note` replaces the memo, which holds up to 2,000 characters.

## Time and interruptions

The [default preset](../configs/harness.v2.json) allows 40 minutes with no fixed turn count. The clock includes observations, successful model requests and tool execution. At the deadline the harness discards any pending reply and starts no further calls. A motion already in progress can finish.

The harness tries a retryable request up to six times, including the first attempt. Failed attempts and retry waits share a separate 10-minute allowance for the episode. If a provider cannot continue the conversation, the harness can rebuild it from the log twice per episode, reusing the current observation. Exhausting either recovery budget ends the run as an infrastructure failure. A latched safety stop or operator interrupt also ends the run.

## Inspect a run

Start with `system_prompt.txt` and `tools.json` to see what this adapter and [preset](configuration.md) exposed. Match a decision in `turns.jsonl` to its images in `frames/`. Look in `trace.jsonl` for timings and `result.json` for the reason the episode ended. For the score, see [simulation results and physical trials](metrics.md).
