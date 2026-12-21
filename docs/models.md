# Model settings

Each [model preset](../configs/models/) sets the API family, the model, its reasoning effort, the output limit per request and the request timeout. The time budget for a run, 40 minutes by default, is set in the [harness preset](configuration.md).

A request that hits a retryable error is attempted up to six times, including the first attempt, and failed requests and retry waits share a separate 10-minute budget per run. A client may need more than one request to complete a reply; the Gemini client, for example, sends continuation requests. The limit of six tool calls applies to the whole decision, however many requests it takes.

## Main benchmark

The main benchmark uses the `high` presets below. The limits apply to each API request.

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

For a first run, follow the [OpenAI example](../README.md#2-run-with-your-own-model). To use another provider, pick its preset from the table above and pass the same name to both the protocol check and the simulation. Use a service that your account has access to. Keep credentials in environment variables and connection options in an untracked local JSON file, and load the credentials for one provider at a time.

| Client | Setup |
|---|---|
| OpenAI Responses | Set `OPENAI_API_KEY`. For a custom endpoint, set `base_url` in a local deployment file or set `OPENAI_BASE_URL`, and see [pricing](metrics.md#compare-runs). |
| Anthropic Messages | Set `ANTHROPIC_API_KEY` for the default Anthropic client. |
| Amazon Bedrock Messages | Set `AWS_BEARER_TOKEN_BEDROCK`. In the deployment file, set `platform` to `bedrock` and give the `region` and the matching `model_id`. Add `base_url` if your Messages endpoint differs from the SDK adapter's default. |
| Gemini API | Set `GOOGLE_API_KEY`. |
| Vertex AI | Unset `GOOGLE_API_KEY`, and set `GOOGLE_APPLICATION_CREDENTIALS` and `GOOGLE_CLOUD_PROJECT`. You can also set `location` in the deployment file. |

For Bedrock, create the `local/` directory and save your region and the model ID for that region in `local/fable.local.json`. Pass the file with `--deployment local/fable.local.json` to both the protocol check and the simulation, and keep the token in the environment.

```json
{"platform": "bedrock", "region": "<region>", "model_id": "<model ID>"}
```

The deployment file selects the endpoint; the preset sets the effort, timeout and output limit.

Run directories contain camera frames, prompts, tool calls and model replies, so keep them private. For API failures the clients record only the HTTP status or exception class. The full error is used locally to classify continuation failures and is not written to the trace.

## Check the protocol

Run the scripted check first. It needs no credentials and passes if the JSON result shows `"ok": true`.

```sh
uv run --locked python -m we_harness.preflight
```

With `--model`, the check sends paid requests. Give the preset name without `.json`, and run only the line for the client you set up.

```sh
uv run --locked python -m we_harness.preflight --model astra-6-3-high
uv run --locked python -m we_harness.preflight --model gemini-4-neon-high
uv run --locked python -m we_harness.preflight --model fable-5-2-high --deployment local/fable.local.json
```

The check runs four decisions on synthetic digit cards to test image reading, tool calls, conversation history and context rotation. To create a provider in Python, load the preset and deployment files as dictionaries and call `we_harness.providers.make(preset, deployment=options)`. Leave out `deployment` for the default client.

### Full protocol check

Install the [robot assets](assets.md) first. The full check uses three rendered camera views, the system prompt and tools of the selected preset, and the same episode loop as a real run. It reads digit cards, uses the memo and tool results across a segment boundary, rebuilds the context after a simulated restart and sends 199 earlier log entries with decision 200. For an ablation preset, it also checks that the text given to the model does not mention any removed capability.

```sh
uv run --locked python -m we_harness.preflight --mode full
uv run --locked python -m we_harness.preflight --mode full --harness configs/harness.v2-no-depth.json
```

To check a real API client, add a model. This makes paid requests, still with simulated views.

```sh
uv run --locked python -m we_harness.preflight --mode full --model astra-6-3-high
```

Without a model, the full check makes seven scripted calls. With a model, it sends the same probes to the API, checks that token usage is reported and counts the successful requests that carried earlier reasoning; a count of zero means that no such request was observed. The restart probe rebuilds a segment locally. The check discards its temporary episode files, and neither mode connects to a physical robot.

## Run a model in simulation

After [installing the robot](assets.md), use the same preset, and the deployment file if you have one, as for the protocol check. The model chooses its own moves. In this guided run it is also asked to demonstrate specific tools:

```sh
uv run --locked python -m we_harness sim --model astra-6-3-high --tool-tour --seed 17 --out outputs/astra-17
```

Leave out `--tool-tour` for free play. Add `--segmentation sam2` to use [SAM 2.1](assets.md#optional-segmentation) and `--video` to render a replay. With `--model`, `--max-decisions` sets a lower decision limit.

For a physical task, use the [controller example](backend.md#wire-a-trial-in-python) with the same provider settings. The `sim` command always runs in MuJoCo.

## Reasoning-effort presets

The reasoning-effort experiments in the report use these presets for GPT-6.2 Astra, Claude Fable 5.2 and Gemini 4 Neon on the 19 core tasks.

| Model | Effort | Max output tokens | Timeout |
|---|---|---:|---:|
| GPT-6.2 Astra | low, medium | 32,000 | 300 s |
| GPT-6.2 Astra | xhigh, max | 64,000 | 900 s |
| Claude Fable 5.2 | low, medium | 32,000 | 540 s |
| Claude Fable 5.2 | xhigh, max | 64,000 | 1,500 s |
| Gemini 4 Neon | low, medium | 65,536 | 540 s |
| Gemini 4 Neon | xhigh | 65,536 | 900 s |

For `high`, use the main benchmark presets. The `xhigh` and `max` presets allow longer requests, and for Astra and Fable they also raise the output limit.
