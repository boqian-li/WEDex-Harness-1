# Model settings

Each [preset](../configs/models/) names the API family, the model, its reasoning effort, the output limit and the request timeout. The output limit applies per request. The default run budget is 40 minutes.

On a retryable error the harness makes up to six attempts, including the first. Failed requests and retry delays have a separate 10-minute budget per run. A client can send continuation requests to complete one reply, as the Gemini client does. The limit of six tool calls applies to each decision, however many requests it takes.

## Main benchmark

Use the `high` presets below for the main benchmark. Each row gives the limits for one API request.

| Model | API model | `--model` | Max output tokens | Timeout |
|---|---|---|---:|---:|
| GPT-6.3 Astra | `gpt-6.3-astra` | `astra-6-3-high` | 32,000 | 300 s |
| GPT-6.2 Astra | `gpt-6.2-astra` | `astra-6-2-high` | 32,000 | 300 s |
| GPT-6.2 Sol | `gpt-6.2-sol` | `sol-6-2-high` | 32,000 | 300 s |
| Claude Opus 5.5 | `claude-opus-5-5` | `opus-5-5-high` | 32,000 | 300 s |
| Claude Fable 5.2 | `claude-fable-5-2` | `fable-5-2-high` | 32,000 | 540 s |
| Gemini 4 Carbon | `gemini-4-carbon` | `gemini-4-carbon-high` | 65,536 | 540 s |
| Gemini 4 Neon | `gemini-4-neon` | `gemini-4-neon-high` | 65,536 | 540 s |

## Choose a client

For a first run, follow the [OpenAI keyboard example](../README.md#2-run-with-your-own-model). To switch providers, choose a preset above and use its name for both preflight and simulation. Select a service available to your account. Keep credentials in the process environment and connection options in an untracked local JSON file. Load the credentials of one provider at a time.

| Client | Setup |
|---|---|
| OpenAI Responses | Set `OPENAI_API_KEY`. Set `base_url` in a local deployment file or set `OPENAI_BASE_URL` to use a custom endpoint. See [pricing](metrics.md#compare-runs). |
| Anthropic Messages | Set `ANTHROPIC_API_KEY` for the default Anthropic client. |
| Amazon Bedrock Messages | Set `AWS_BEARER_TOKEN_BEDROCK`. Supply `platform` set to `bedrock`, `region` and the corresponding `model_id` in the deployment file. Use `base_url` if your Messages endpoint differs from the SDK adapter default. |
| Gemini API | Set `GOOGLE_API_KEY`. |
| Vertex AI | Unset `GOOGLE_API_KEY`. Set `GOOGLE_APPLICATION_CREDENTIALS` and `GOOGLE_CLOUD_PROJECT`. Optionally supply `location` in the deployment file. |

For Bedrock, create the `local/` directory and save `local/fable.local.json` with your region and the model ID for that region. Pass the file with `--deployment local/fable.local.json` to both preflight and simulation. Keep the token in the environment.

```json
{"platform": "bedrock", "region": "<region>", "model_id": "<model ID>"}
```

Deployment files select the endpoint. The preset controls effort, timeout and output limits.

Keep run directories private. They include camera frames, prompts, tool calls and model replies. The clients record the HTTP status or exception class for API failures. They use the original error locally to classify continuation failures and omit the raw error from the trace.

## Check the protocol

Run the scripted check first. It uses no credentials. Look for `"ok": true` in the JSON result.

```sh
uv run --locked python -m we_harness.preflight
```

Adding `--model` sends paid requests. Use the preset name without `.json`. Run just the command for the client you configured.

```sh
uv run --locked python -m we_harness.preflight --model astra-6-3-high
uv run --locked python -m we_harness.preflight --model gemini-4-neon-high
uv run --locked python -m we_harness.preflight --model fable-5-2-high --deployment local/fable.local.json
```

The four-turn check uses synthetic digit cards to test image reading, tool calls, conversation history and context rotation. To create a provider in Python, load the preset and deployment JSON as dictionaries and call `we_harness.providers.make(preset, deployment=options)`. Omit `deployment` for the default client.

### Full protocol check

Install the [robot assets](assets.md) first. The full check uses three rendered camera views, the selected system prompt and tools, and the same episode loop as a run. It reads digit cards, exercises the memo and tool responses across a segment boundary, rebuilds context after a simulated restart and sends 199 previous log entries for decision 200. Ablation checks inspect the text supplied to the model for references to removed capabilities.

```sh
uv run --locked python -m we_harness.preflight --mode full
uv run --locked python -m we_harness.preflight --mode full --harness configs/harness.v2-no-depth.json
```

To check a real API client, select a model. This command makes paid requests using simulated views.

```sh
uv run --locked python -m we_harness.preflight --mode full --model astra-6-3-high
```

By default the full check makes seven scripted calls. With a model it sends the same probes to the API, checks token reporting and counts successful requests that carried earlier reasoning. A zero replay count means no such exchange was observed. The restart probe rebuilds a segment locally. Temporary episode files are discarded after the check. Neither mode connects to a physical robot.

## Run a model in simulation

After [installing the robot](assets.md), use the same preset and optional deployment file as in preflight. The model chooses its own moves. This guided run asks it to demonstrate specific tools.

```sh
uv run --locked python -m we_harness sim --model astra-6-3-high --tool-tour --seed 17 --out outputs/astra-17
```

Omit `--tool-tour` for free play. Add `--segmentation sam2` for [SAM 2.1](assets.md#optional-segmentation) and `--video` for a replay. With `--model`, use `--max-decisions` to set a lower turn limit.

For a physical task, use the [controller example](backend.md#wire-a-trial-in-python) with the same provider settings. The `sim` command always runs MuJoCo.

## Reasoning-effort presets

The reasoning-effort experiments in the report use these presets for Astra 6.2, Fable 5.2 and Gemini 4 Neon on the 19 core tasks.

| Model | Effort | Max output tokens | Timeout |
|---|---|---:|---:|
| Astra 6.2 | low, medium | 32,000 | 300 s |
| Astra 6.2 | xhigh, max | 64,000 | 900 s |
| Fable 5.2 | low, medium | 32,000 | 540 s |
| Fable 5.2 | xhigh, max | 64,000 | 1,500 s |
| Gemini 4 Neon | low, medium | 65,536 | 540 s |
| Gemini 4 Neon | xhigh | 65,536 | 900 s |

Use the main benchmark presets for `high`. The `xhigh` and `max` presets allow longer requests and raise the output limit for Astra and Fable.
