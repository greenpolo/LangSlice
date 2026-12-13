# The job commands: `langslice job`

`langslice job FOLDER COMMAND` is the command line of the session that sets a
registration up and checks it: a coding agent with a shell (Claude Code,
Antigravity, Codex) makes a job with it, writes the message that launches a
registration agent, reads the job's status and exports its results. It does
not register: a registration agent works through the
[MCP tools](mcp.md), and through scripts of its own with the
[Python library](../developers/library.md) when it has a shell. Every call
prints one JSON envelope.

## Start a job

```bash
langslice job sections/ init --tasks position,transform,nonlinear
langslice job sections/ launch --role register
langslice job sections/ status
langslice job sections/ export_maps
```

`FOLDER` can be the image folder or its job folder. `init` runs no agent.
The job contains identical `AGENTS.md` and `CLAUDE.md` reference cards;
`init` writes `TOOLS.md` beside them: every tool of the job with its
description and its arguments (type and default), the words `schema` gives
as JSON. `langslice job FOLDER schema init` lists the initialization flags.

| Command | What it does |
|---|---|
| `init` | Create the job for a folder of section images, or continue the one there |
| `launch` | The message that launches the registration agent |
| `status` | The job's sections, their positions, transforms and deformations, and whether it is submitted |
| `machine` | What the computer is busy with: GPU, processors, memory, disks and the processes using them, each with its job, now and per minute of the last 15 |
| `review-comments` | The comments left in the LangSlice window, with their pictures saved as files |
| `export-maps [--sections NAME ...] [--full-resolution]` | Write the job's maps (and `cells_ccf.csv` when the job has cell maps), the QuickNII and VisuAlign files and their PNGs, from its present state |
| `runs [ID]`, `wait [ID]` | A long call's or a script's background run |
| `env`, `python [--background] SCRIPT` | The job's own Python environment |
| `schema [TOOL ...]` | Every tool's description and arguments, or a command's flags |

`status`, `machine`, `review-comments` and `export-maps` (snake case works too:
`export_maps`) each take `--dry-run` (`export-maps` lists the files it would
write and writes none), `--background` and `--verbose`.

## Projects: `langslice project`

`langslice project FOLDER COMMAND` edits a project, the one file the LangSlice
window edits too (`langslice-project.json`, [file formats](../reference/file_formats.md#projects-langslice-projectjson)):
the window shows each change as the file changes. Every call prints one JSON
envelope whose `result` is the project as it now stands, what keeps it from a
run (`problems`) and the brains no agent registers yet (`unassigned`).

```bash
langslice project "D:/Exp12 cFos" new
langslice project "D:/Exp12 cFos" add D:/Imaging/slide01 D:/Imaging/slide02
langslice project "D:/Exp12 cFos" rename F38_BDA F38
langslice project "D:/Exp12 cFos" set --atlas whs_sd_rat_39um --thickness-um 40
langslice project "D:/Exp12 cFos" assign F38 --agent agent-1
langslice project "D:/Exp12 cFos" prepare
```

| Command | What it does |
|---|---|
| `new [--name NAME]` | Make the project in the folder (made when missing) |
| `show` | Print the project |
| `add PATH ... [--brain NAME]` | Add images or folders of images; without `--brain` they are grouped into proposed brains by the name before the section number, else by folder |
| `move IMAGE ... --to BRAIN` | Move images to a brain (made when new); a brain left empty is dropped |
| `order BRAIN IMAGE ...` | Put a brain's images in order |
| `rename OLD NEW` | Rename a brain |
| `set [--brain NAME] ...` | The project's settings, or one brain's: `--atlas`, `--plane`, `--thickness-um`, `--interval-um`, `--pixel-size-um` (for a brain whose files differ, JSON `{file name: um}`, inline or a file's path); a brain's `--stain`, `--registration FILE`, `--notes`; the project's `--tasks` and `--instructions` |
| `assign BRAIN --agent NAME [--model M] [--effort E]` | Give a brain to an agent (made when new) |
| `prepare` | Make or continue each brain's job folder (`brains/<brain>/`) from the project |

A write made after someone else changed the file is refused with
`STALE_INPUT`: run the command again on the project as it now stands.

## Launch prompts

A registering agent's instructions are never in a command's output it reads
itself: they are the message that launched it. `langslice job FOLDER launch`
prints that message as `result.prompt` and the agent it is for as
`result.role`, `register`, the one registering agent: the MCP tools and a
shell. It saves the exact text in `logs/launches/<six-digit number>_<role>.md`; the
main session passes it unchanged as the registration subagent's whole prompt.
It is one line naming the job folder and `start_job`, then the job statement
worded for MCP, with a paragraph on scripts after the opening's: the interpreter of
the job's own Python environment (`launch` makes `env/` when it is missing),
the command that installs a package into it, how a script opens the job
(`langslice.open_job`: every tool as a method; for a method of its own, the
proposals `job.section(name)` makes and `job.write` writes), that the tools and the scripts see each other's writes, and where
the machine (cores, memory and the GPU, and that GPU code of its own runs
inside `langslice.plugin_api.gpu_turn` to share the GPU queue) and where
its files go (`scripts/`, `scratch/`). Run `launch` again for each launch: it
reflects the job as it stands. The `register` subagent's system prompt is
the built-in agent's fixed text with its scripts added, the same for every job.

The engines (Elastix, FireANTs, STalign, SPOmiAlign, emlddmm, DeepSlice) are
no tools: a script calls them as `langslice.engines.*` and writes their
proposals with `job.write`. A job made with tools of your own
([plugins](../developers/plugins.md): `langslice linear run FOLDER --plugins
MODULE:FACTORY`, or `create_job(plugins=...)` in Python) has those after the others in `schema`, `TOOLS.md` and the reference card.

## The tools are not commands

The command line runs four tools, `status`, `machine`, `review-comments`
and `export-maps`. Any other tool (`look`, `mark_damage`, `submit` and the rest) is refused with `TOOL_OFF`, its message saying where it
is: a registration agent's MCP tool, or `langslice.open_job(FOLDER).TOOL(...)`
in a script. `langslice job --help` lists the commands.

Tool names and arguments are shared by MCP, the library and the built-in
agent. `langslice job FOLDER schema TOOL [TOOL ...]` gives the exact arguments
enabled for that job, its tool plugins' included: one tool's entry, or several (separate or
comma-separated) under `verbs`, every tool's without one. A FOLDER that holds
no job declares every argument, and a plugin's tool is unknown there. Sections
are named by image filename (a unique stem also works), never by number.

`export_maps` writes the job's maps from its present state, submitted or not
(`submit` writes no maps). When the job has cell
maps (`init --cells`), it writes `sections/<name>/cells_ccf.csv`: every cell of
every channel with its atlas micrometres and region, and `fitted_on`, whether a
fit of the section's current registration read an image made from that
channel. The reply's `circular` names the sections and channels where that is
so (counting those cells is circular), and `cells_skipped` the sections and
channels with no cells written. It is a long call:

```bash
langslice job sections/ export_maps
langslice job sections/ export_maps --background
langslice job sections/ runs
langslice job sections/ wait
```

Called without `--background` it starts a background run and waits for it, at
most 30 seconds: it answers with the run's answer (its `result` carries `run`),
or, while the run still runs, with `ok` true, `result` the run's `id`,
`state` `running`, `waited_s` and a message, and `next` the command that
waits again. The run goes on whatever happens to the command, so a harness
that ends a command it has left running (Codex does, about ten seconds after
the agent's own code stops waiting on it, however long the command had run)
ends only the waiting; `runs` lists the run and `wait` collects it. Ctrl-C on
the call ends the run too. `--background` answers at once with the run id.
`runs ID` and `wait ID` address a particular run. `wait` answers within 540
seconds (nine minutes, under a shell's ten-minute command limit) the same
way: the run's answer, or its state `running` (`ok`, exit 0) and the command
that waits again; a run whose process ended without an answer is `INTERNAL`
(exit 4). `--timeout SECONDS` sets how long it waits.

`python --background SCRIPT [ARGS ...]` starts a script of the agent's as a
run of its own: it answers at once with the run id and the log
(`logs/runs/<id>.log`, the script's output), and `wait` answers when the
script ends with its `exit` code and `log_tail`, its log's last 40 lines (also
while it still runs), so an agent blocks on one command instead of polling
the log.
A detached run needs a shell that lets a process outlive the command that
started it; a sandbox that ends them when the command returns (Claude Code's)
loses every run (`INTERNAL`). `LANGSLICE_DETACH=0` runs the call in the
calling process, as one call, and `1` detaches it; unset, it is detached
except under Claude Code (`CLAUDECODE` set).

## Replies

Stdout contains one JSON envelope; diagnostics go to stderr:

```json
{"ok":true,"result":{"status":"ok"},"artifacts":[],"warnings":[],"next":[]}
```

`result` contains the reply; `--verbose` includes its full text and stack
rows. `artifacts` lists absolute file paths and kinds. A failed call has an
`error` with a `code` and a `message` that says what to do next (an unknown
flag's message ends with the command's usage).

| Exit code | Meaning |
|---|---|
| 0 | Successful call, or a long run still running when the call or `wait` answered |
| 2 | Invalid command, arguments, section or job path |
| 3 | Job refusal or write-lock timeout |
| 4 | Internal error or background run that ended without an answer |

A coding agent that writes its own method (an affine, a displacement field, an
outside engine's answer) puts its result into the job as a proposal through the library's
`job.write` ([your own method](../developers/library.md#your-own-method)); the job folder's
card points to it.

The library caps no pictures per call: `look`, `make_image` and the change
tools save and return every picture they draw. What still limits a call is
any limit a tool plugin declares; the job card states it, and the refusal
(`BAD_ARGUMENT`) says why. (LangSlice's own agent and MCP keep four pictures
per call.)

## The job's own Python environment

`langslice job FOLDER env` makes `env/` in the job folder when it is missing
and answers with its `python`: a virtual environment that also imports every
package of the environment LangSlice runs in (LangSlice included), with its
own packages first. `env install PACKAGE [PACKAGE ...]` installs pip
packages into it (uv when it is on the PATH, which links each package from
its cache, so a package used by many jobs is stored once; else pip), and lists
the environment's packages, pinned, in `scripts/requirements.txt`.
`env remove` deletes `env/` and keeps that list; the next `env` rebuilds the
environment from it. LangSlice's own environment is never changed.

`langslice job FOLDER python SCRIPT [ARGS ...]` runs a script with that
python (making `env/` first when it is missing). A relative SCRIPT that is not
a file from the working folder is the job folder's, so `scripts/NAME.py` runs
the job's script from any folder (`sys.argv[0]` is then its absolute path).
Its stdout, stderr and exit
code are the script's, as `env/bin/python SCRIPT ARGS` (`env\Scripts\python.exe`
on Windows) gives them: `sys.argv`,
the working folder, the script's folder first on `sys.path`, then the
environment's own packages, then LangSlice's.

## Transcripts

`langslice session-end --harness claude-code|antigravity` is the hook the
Claude Code and Antigravity plugins run when a registration agent's session
ends. It reads the hook's JSON on stdin, finds the job folders the transcript
names (its `langslice job FOLDER ...` commands, `open_job(...)` calls and MCP
`start_job` calls, by `image_folder`) and
copies the transcript into each one's `trace/<harness>_<session id>.jsonl`,
beside the built-in agent's traces, inline image data replaced by its size.
When the transcript submitted the job (a `submit` command, call or MCP tool
call), or the job's own `state.json` says it is submitted (a submit the
transcript does not show: one made in a script, or through a shell variable),
the job's `env/` is removed (its package list kept).

Beside each copy it writes `trace/<harness>_<session id>.launch.json`: the
agent's first user message compared with the job's saved launch prompts
(`logs/launches/`). `verbatim` is true when it equals one (trailing whitespace
aside); `launch` names that file, or the closest; `similarity` is difflib's
ratio over the words; `first_difference` is the character index where they
part (null when verbatim); `expected_chars` and `got_chars` are the lengths.
It is `{"checked": false, "reason": ...}` when the job has no saved launch
prompt or the transcript has no first user message that can be read (Claude
Code's user records and Antigravity's `USER_INPUT` steps are read). It never
fails the session and prints `{}`.

## Ready-made setups

[Claude Code](https://github.com/greenpolo/LangSlice/blob/main/connectors/claude-code/README.md),
[Antigravity](https://github.com/greenpolo/LangSlice/blob/main/connectors/antigravity/README.md)
and [Codex](https://github.com/greenpolo/LangSlice/blob/main/connectors/codex/README.md).
Each gives the coding agent two registration roles, each an agent file in the
connector:

| Role | Tools |
|---|---|
| `register` | LangSlice's MCP tools, and a shell and file tools for scripts of its own with the [Python library](../developers/library.md), run with the job's own Python. The Claude Code and Antigravity plugins ship the MCP server; for Codex the plugin's `setup` skill writes it into Codex's `config.toml` with `[features] mcp_tool_list_changed = true`, so the job's tools appear after `start_job`. The server holds one job at a time: one `register` per session |

