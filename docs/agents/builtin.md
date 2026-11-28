# The built-in agent

`langslice linear run FOLDER` runs LangSlice's own agent session on a job,
with a model LangSlice calls itself.

## Run it

```bash
langslice linear run sections/ --tasks position,transform
langslice linear run sections/ --tasks position,transform,nonlinear --nonlinear-provider none
langslice linear run sections/ --registration quicknii.json
```

One session handles the whole stack and ends at `submit`. Its system prompt
is one short text, the same for every job (the coding-agent connectors'
`register` subagent uses the same text, and `register-scripting` the same with
its scripts added); the job statement, the user's notes, the opening pictures and the
status table are its first message.
All three tasks are on by default, except those the supplied inputs settle
(`--positions`, `--transforms`); `--registration` imports a linear
placement and leaves `nonlinear` alone. The agent chooses its sequence of
tools, regions and fit settings. Nonlinear registration can fit to the stain
alone or use optional image-model border traces.

For model access, `langslice login` signs in with ChatGPT; API providers use
`OPENAI_API_KEY` or `GEMINI_API_KEY` / `GOOGLE_API_KEY` (also read from `.env`).
An optional image model has its own provider setting and credentials.

Claude models run in `langslice linear run` through the Anthropic API:
`--model anthropic-api/<model id>` (install the extra into LangSlice's
environment: `PY -m pip install "langslice[anthropic]"`, or `"FOLDER[anthropic]"`
from the source, as in [Install](install.md)). The key is `ANTHROPIC_API_KEY` (a key
saved in the LangSlice window's Settings is loaded as it), else the file
`~/.langslice/anthropic_api_key`. `--reasoning` sets Claude's
effort (`low`, `medium`, `high`, `xhigh`, `max`) with adaptive thinking whose
summary is written to the run trace, and the system prompt and the newest
message are marked for prompt caching.

## Job settings

Every job setting, with its flag, default and when to change it, is in
[Job settings](../reference/settings.md); `langslice linear run --help` and
`langslice job FOLDER schema init` are the complete flag reference.
`langslice linear run` takes the flags of `langslice job FOLDER init`, and
these of its own:

| Flag | What it does |
|---|---|
| `--model` | The model that drives the run (default `openai-oauth/gpt-6.1-sol`). Without `--model`, the model chosen in the LangSlice window's Settings (`~/.langslice/settings.json`) is used, with its reasoning effort unless `--reasoning` is given; the run prints the model it took from there. |
| `--reasoning` | Reasoning effort (OAuth default `medium`). |
| `--no-debrief` | No closing call asking what tools the agent missed. |
| `--trace-dir` | A second folder for the run's trace (also `langslice mcp`). |
| `--plugins`, `--plugin-config` | Tools of your own, and the engines' options ([tool plugins](../developers/plugins.md)). |
| `--gui` | Opens the [LangSlice window](../developers/gui.md) on the job. |

`--enabled` (also on `init`) switches on the tools that start off:
`trace_borders` (with the image model saved in the LangSlice window's
Settings), `deepslice_place`, `brainways_ap`
([settings](../reference/settings.md#enabled)).

`--nonlinear-image-prompt FILE` replaces the base prompt `trace_borders` sends the
image model for this job; start from
`langslice.default_prompt(provider, plane)`. The agent is shown it as the
base it may edit per section, and its traces are recorded as an untested
profile (`custom`).

An interrupted job resumes from its checkpoint. Resuming with different
supplied inputs is refused with `STALE_INPUT`, and `init` with other job
settings than the saved job's with `STALE_INPUT`; `--no-resume` starts the job
over. Every write is checkpointed and undoable. Calls through different
interfaces pick up each other's saved changes. A write runs alone under the
job folder's lock, waiting while another writer holds it (up to 300 s, then
`BUSY`). Reads (`look`, `zoom`, `status`, the atlas and job-folder tools) run
side by side and never wait for another process's writer; they read the job
as it was last saved. A long tool (the fits, the plane searches, `make_image`,
`export_maps`, `deepslice_place`, `brainways_ap`) computes beside the other
calls and takes the lock only to save; a section whose inputs changed
meanwhile is refused with `STALE_INPUT`. The calls an agent makes together in
one turn run together, on MCP and in the built-in agent.

The built-in agent prints token usage per model call. LangSlice sets no limit
on model turns, tool calls, tokens or time, and nothing stops a run for what it
has spent. Spend is reported to whoever runs LangSlice, never to the model:

- On the ChatGPT OAuth lane, which reports the account's usage window, a
  `[spend]` warning is logged each time this run's share of the window (its
  rise since the run's first reading) passes another 10 percentage points.
- On the API-key lanes (`anthropic-api`, `openai-api`, `gemini-api`) a running
  dollar estimate from per-token list prices (input, cached input, output;
  thinking tokens as output; Claude input that is not a cache read as a cache
  write) is warned at $5, $10, $20, $40 and so on, doubling. A model without a
  price in `doors/agent/spend.py` is said so once, with no estimate.
- Each warning also reaches the live event stream as a `spend` event and the
  trace as a `spend` record. The account so
  far is written to `exports/spend.json` in the job folder after every model
  call; the final account is written there when the session ends, also when
  it fails part-way, and is the `spend` field of the trace's `summary` and of
  the `complete` event.


## Logs and credentials

The built-in agent always writes a JSONL trace to the job's `trace/` folder.
`--trace-dir`, else `LANGSLICE_TRACE_DIR`, names a second folder: the same
file is written there too, line by line as the run goes. It records model and
tool events; images are described by type, size and byte count rather than
embedded. MCP traces record calls and results, not the host model's private
conversation. Every tool call on every door (the built-in agent, MCP, the
agent CLI, a script) is a `tool_start` and a `tool_end` line in the job's
`logs/events.jsonl` ([format](../reference/file_formats.md#events-logseventsjsonl)). The
agent CLI logs every call in `logs/calls.jsonl` (the verb,
its arguments as given, the outcome, an error's code and message, the
artifacts, the seconds) and keeps each call's whole envelope, as printed, in
`logs/calls/<n>_<verb>.json`, which the call's line names under `reply`, so a
reply the harness cut short or the agent did not keep is still in the job; it
uses `LANGSLICE_TRACE_DIR` for additional tool traces. The Claude Code and
Antigravity plugins copy a registration agent's own transcript into the
job's `trace/` folder when its session ends ([transcripts](cli.md#transcripts)).

The `openai-oauth` agent transport automatically retries connection failures,
timeouts, HTTP 408/409/429 and 5xx errors (including 507), and early
`response.failed` events reporting server overload, server errors or temporary
rate limits. HTTP and event failures share a budget of three retries; event
failures are retried only before any model output arrives. It logs each retry and waits
2, 4 and 8 seconds with jitter, honoring a longer `Retry-After` up to 60
seconds. Longer server delays, explicit quota exhaustion, certificate errors
and other permanent failures stop the run. A 401 can refresh credentials once.
Stream failures are surfaced without replaying partially delivered tool calls;
image edits are not covered by these request retries.

`langslice login` stores OAuth credentials in
`~/.langslice/openai_auth.json`; `LANGSLICE_OPENAI_AUTH` overrides that path.
LangSlice uses its own login. The LangSlice window's Settings can also save
API keys, the Claude key among them, in
`~/.langslice/provider_credentials.json` (`%USERPROFILE%\.langslice\` on
Windows); a saved Claude key is loaded as `ANTHROPIC_API_KEY`. Explicit
environment variables take precedence. Credential presence is checked offline when deciding
whether to offer `trace_borders`.
