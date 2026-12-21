# Score a run

Every new run directory gets a `.gitignore` that keeps images, prompts and model replies out of ordinary Git commits, even when you choose a custom `--out` path.

`provenance.json` records the kind of run: physical trials are `run`, the keyboard demo is `simulation` and the camera check is `observation`. The scorer leaves both checks out of trial rates, and `--only-runs` also leaves them out of exported tables. Older files without a mode are treated as runs, so when scoring those, select only physical trial directories.

## Read a simulation result

Start with `simulation.json`, which answers three separate questions.

| Field | Meaning |
|---|---|
| `task_success` | The player played the four notes in order, played the chord and released both keys. |
| `outcome` | How the episode ended. `model_done` means the player declared the task done. |
| `scene_ok` | The scene scan and updates with depth passed, including SAM calls when enabled. Presets without depth skip this check. |

`ok` is true only if the task succeeded, the outcome is `model_done` and `scene_ok` passed. `events` gives the order of contacts. `tools_used` lists the distinct tools that succeeded during model or scripted decisions, not counting the automatic opening scan. With `--video`, the simulator saves the pose history in `sim-poses.npy` and renders a replay without the waits for model replies.

A scripted player decides locally, so its `metrics.json` can show "0 answered requests" even when the scene passes. Use `simulation.json` for the score.

## Review a physical run

Use `frames/` and `turns.jsonl` to match each decision to its observation and tool results. `result.json` gives the final outcome, and `provenance.json` the task and settings. Human judgments go in `label.json`; the scorer copies them to `judgment` in `metrics.json` and exports the outcome as `judged_success` in the per-run CSV.

The [Python example](../examples/integration.py) creates `label.json` after the episode, with the task's steps ready to mark. For [Balls into a bin](../tasks/README.md#balls-into-a-bin), mark all six steps and judge whether the bin stayed upright with all three balls inside.

Run these commands from the repository root, replacing `outputs/balls-01` with your trial directory.

```sh
uv run --locked python -m we_harness.metrics outputs/balls-01
uv run --locked python -m we_harness.metrics --print outputs/balls-01
```

The first command writes `metrics.json` and creates the label file if it does not exist. Fill in the label and run the command again to update the metrics; existing labels are kept. The second command prints the current result without writing any files.

- Record whether the attempt is valid, and the reason for excluding any attempt. Judge the final outcome against `overall` in [the task catalog](../tasks/tasks.json).
- In this scorer, `steps` is a list of objects with `name` and `success`. Mark each judged step `true` or `false`. A step left at `null` is unjudged, and the step rate is then undefined.
- Include every step of the task rubric. The step rate is the fraction of steps completed. Judge overall success separately.
- `model_done` only records the model's claim. Keep infrastructure failures and unjudged attempts separate from judged failures.

## Compare runs

After labeling, export the run records and a per-task breakdown, replacing the example paths with your run directories. `--no-write` leaves the files in each run directory unchanged.

```sh
uv run --locked python -m we_harness.metrics --only-runs --no-write \
  --csv outputs/runs.csv --pivot-csv outputs/by-task.csv --md outputs/summary.md \
  outputs/run-1 outputs/run-2
```

`end.counts_for_rates` in each run's `metrics.json` shows whether the run counts. By default, a run counts if it has at least one decision and ends in `model_done`, `gave_up` or `over_budget`. Setting `valid` to `false` excludes a run, and setting it to `true` includes an operator or safety stop that is otherwise eligible. Infrastructure failures, incomplete runs and preflight stops are always left out.

Use `--merge-resumed` to combine the segments of a trial that was resumed after an infrastructure failure. In `provenance.json`, the `resumed` object names the previous run (`from_run`), its outcome (`from_outcome`, set to `infra_failure`), the next decision (`first_decision`) and the time already used (`elapsed_s_carried`). The resumed trial keeps the original budget, and a trial that reaches its limit still counts.

| Metric | Calculation |
|---|---|
| `success_rate` | Judged successes divided by the counted runs that have a yes or no judgment. |
| `per_step_success_mean` | Mean of the step rates available for counted runs. |
| `cost_per_judged_success` | Total model cost of the judged, counted runs, failures included, divided by the number of judged successes. |
| `cost_per_self_reported_done` | Total model cost of all counted runs divided by the number of runs that report success. |

Model cost is computed from the recorded usage and the [list prices](../configs/prices.json). For example, a failed run that costs USD 2 and a successful run that costs USD 3 give USD 5 per success. A cost ratio is undefined if its denominator is zero or any cost in its numerator is missing.

If you set `base_url` or `OPENAI_BASE_URL`, the OpenAI client's `path` is recorded as `custom_endpoint`. To compute its costs, pass a price table with an `openai-custom` entry via `--prices`; otherwise the cost is reported as unavailable.

For the benchmark success rate, average the per-task success rates in the pivot table, so that each task has equal weight.
