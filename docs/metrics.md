# Score a run

Each new run directory includes a `.gitignore` that keeps images, prompts and model replies out of ordinary Git commits, even with a custom `--out` path.

The harness records the mode in `provenance.json`. Physical trials use `run`. The keyboard demo uses `simulation` and the camera check uses `observation`. The scorer excludes both checks from trial rates. Use `--only-runs` to omit them from exported tables. Older files without a mode count as runs, so select only physical trial directories for those files.

## Read a simulation result

Open `simulation.json` first. It separates three questions.

| Field | Meaning |
|---|---|
| `task_success` | The player completed the four notes in order, played the chord and released both keys. |
| `outcome` | How the episode ended. `model_done` means the player claimed success. |
| `scene_ok` | The depth-enabled scene scan and updates passed, including SAM calls when enabled. Presets without depth skip this check. |

`ok` requires task success, `model_done` and `scene_ok`. Check `events` for the order of contacts. `tools_used` lists distinct tools that returned success during model or scripted turns. It excludes the automatic opening scan. With `--video`, the simulator saves the pose history in `sim-poses.npy` and renders a replay that skips the wait for model replies.

A scripted player makes decisions locally. Its `metrics.json` can show “0 answered requests” even when the scene passes. Use `simulation.json` to check the score.

## Review a physical run

Use `frames/` and `turns.jsonl` to match each decision to its observation and tool results. Check `result.json` for the final outcome and `provenance.json` for the task and settings. Record human judgments in `label.json`. The scorer writes them to `judgment` in `metrics.json` and exports the outcome as `judged_success` in the per-run CSV.

The [Python example](../examples/integration.py) creates `label.json` after the episode, with the task’s steps ready to mark. For [Balls into a bin](../tasks/README.md#balls-into-a-bin), mark all six steps and judge whether the bin stayed upright with all three balls inside.

Run from the repository root. Replace `outputs/balls-01` with your trial directory.

```sh
uv run --locked python -m we_harness.metrics outputs/balls-01
uv run --locked python -m we_harness.metrics --print outputs/balls-01
```

The first command writes `metrics.json` and creates the label file if needed. Fill in the label, then run the command again to refresh the metrics. Existing labels are preserved. The second command prints the current result without writing files.

- Record whether the attempt is valid and why any attempt is excluded. Mark the final outcome against `overall` in [the task catalog](../tasks/tasks.json).
- For this local scorer, `steps` is a list of objects with `name` and `success`. Mark a judged step `true` or `false`. An unjudged entry stays `null` and leaves the step rate undefined.
- Include every step in the task rubric. The step rate is the fraction completed. Judge overall success separately.
- `model_done` records a model claim. Keep infrastructure failures and unjudged attempts separate from judged failures.

## Compare runs

After labeling, export the run records and a per-task breakdown. Replace the example paths with your run directories. `--no-write` leaves the individual run files untouched.

```sh
uv run --locked python -m we_harness.metrics --only-runs --no-write \
  --csv outputs/runs.csv --pivot-csv outputs/by-task.csv --md outputs/summary.md \
  outputs/run-1 outputs/run-2
```

Check `end.counts_for_rates` in each run's `metrics.json`. By default, a run counts if it includes a decision and ends in `model_done`, `gave_up` or `over_budget`. Setting `valid` to `false` excludes it. Set `valid` to `true` to include an otherwise eligible operator or safety stop. Infrastructure failures, incomplete runs and preflight stops stay out.

Use `--merge-resumed` to combine segments after an infrastructure failure. In `provenance.json`, the `resumed` object identifies the previous run (`from_run`), its outcome (`from_outcome` set to `infra_failure`), the next decision (`first_decision`) and the time already used (`elapsed_s_carried`). Recovery uses the original trial budget. A trial that reaches its limit still counts.

| Metric | Calculation |
|---|---|
| `success_rate` | Human-judged successes divided by counted runs with a yes or no judgment. |
| `per_step_success_mean` | Average of the individual step rates available for counted runs. |
| `cost_per_judged_success` | Total model cost of the judged, counted runs, including failures, divided by human-judged successes. |
| `cost_per_self_reported_done` | Total model cost of all counted runs divided by the number that report success. |

Model cost uses recorded usage and [list prices](../configs/prices.json). A failed run costing USD 2 and a successful run costing USD 3 give a cost of USD 5 per success. Each cost ratio is undefined if its denominator is zero or any cost in its numerator is missing.

Setting `base_url` or `OPENAI_BASE_URL` records the OpenAI path as `custom_endpoint`. To calculate costs, supply a price table with an `openai-custom` entry via `--prices`. Otherwise the cost is unavailable.

For the benchmark success rate, average the per-task success rates in the pivot table, giving each task equal weight.
