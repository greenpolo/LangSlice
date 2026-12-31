# The job commands: `langslice job`

`langslice job FOLDER COMMAND` is the command line of the session that sets a
registration up and checks it: a coding agent with a shell (Claude Code,
Antigravity, Codex) writes the message that launches a registration agent,
runs the job's own Python, and runs the fresh-eyes review. It does not
register: a registration agent works through the [MCP tools](mcp.md), and
through scripts of its own with the
`help(langslice)` when it has a shell. Every command
but `python` prints one JSON envelope.

## Commands

```bash
langslice project "D:/Exp12 cFos" prepare
langslice job "D:/Exp12 cFos/brains/F38" launch
langslice job "D:/Exp12 cFos/brains/F38" python -c "import langslice; print(langslice.open_job(r'D:/Exp12 cFos/brains/F38').status())"
```

`FOLDER` can be the image folder or its job folder; `langslice project`
makes the job folders, and a script makes one with `langslice.create_job`.
The job folder holds the `AGENTS.md` reference card (`CLAUDE.md` imports it:
the job folder's files, its coordinates and worked examples of scripts) and
`ENGINES.md`.

| Command | What it does |
|---|---|
| `launch` | The message that launches the registration agent |
| `env`, `python SCRIPT`, `python -c CODE` | The job's own Python environment |
| `snapshot`, `compare SNAPSHOT`, `put-back SNAPSHOT SECTION ...` | The fresh-eyes review's steps ([below](#the-fresh-eyes-review)) |

Every tool is a method of the job a script opens
(`langslice.open_job(FOLDER).status()`, `.review_comments()`,
`.export_maps()`, `.machine()`), and a registration agent has most of them as MCP
tools; any other command is refused, its message saying so. Every command runs
in the foreground until it answers.

## Projects: `langslice project`

`langslice project FOLDER COMMAND` edits a project, the one file the LangSlice
window edits too (`langslice-project.json`, [file formats](../reference/file_formats.md#projects-langslice-projectjson)):
the window shows each change as the file changes. Every call prints one JSON
envelope whose `result` is the project as it now stands, what keeps it from a
run (`problems`), the brains no agent registers yet (`unassigned`) and each brain's
files that give no pixel size (`pixel_size_unknown`: no setting gives one and the file's
tags say none, as in every PNG and JPEG). `prepare` and `launch` warn about those:
ask the user for the scans' micrometres per pixel and `set pixel_size_um=N`.

```bash
langslice project "D:/Exp12 cFos" new
langslice project "D:/Exp12 cFos" add D:/Imaging/slide01 D:/Imaging/slide02
langslice project "D:/Exp12 cFos" rename F38_BDA F38
langslice project "D:/Exp12 cFos" set atlas=whs_sd_rat_39um thickness_um=40
langslice project "D:/Exp12 cFos" assign F38 --agent agent-1
langslice project "D:/Exp12 cFos" prepare
```

| Command | What it does |
|---|---|
| `new [--name NAME]` | Make the project in the folder (made when missing) |
| `show` | Print the project, and in `window` what the LangSlice window shows now |
| `add PATH ... [--brain NAME]` | Add images, slides (`.czi`, `.nd2`, `.lif`, `.vsi`, `.svs`, `.ndpi`, OME-Zarr, multi-image OME-TIFF), QuPath projects or folders of them; each slide's sections and each QuPath image are converted into the project's `converted/` first (progress on stderr, each file left out in `warnings`); without `--brain` they are grouped into proposed brains by the name before the section number (a slide's sections by the slide's name, a QuPath project's by its folder), else by folder (also when a folder's names differ only in their digits, as in Allen's `s002_102127698`) |
| `move IMAGE ... --to BRAIN` | Move images to a brain (made when new); a brain left empty is dropped |
| `order BRAIN IMAGE ...` | Put a brain's images in order |
| `rename OLD NEW` | Rename a brain |
| `set [--brain NAME] KEY=VALUE ...` | The project's settings, or one brain's, each value JSON (a bare word is text; `null` gives a brain's setting back to the project's) and checked as the project file is: `atlas`, `plane`, `thickness_um`, `interval_um`, `pixel_size_um` (for a brain whose files differ, JSON `{file name: um}`, inline or a file's path); a brain's `stain`, `registration` (a file), `notes`, `cells` (JSON, inline or a file's path); the project's `tasks`, `instructions`, `exports`, `programs` (lists, such as `'programs=["codex"]'`: the programs the person runs agents in, of `claude-code`, `codex` and `antigravity`, whose models the window offers) and the fresh-eyes `review`: `'review={"model": "sonnet", "effort": "low", "rounds": 2}'` turns it on (model `""`: the main session's model), `review=null` turns it off |
| `assign BRAIN --agent NAME [--model M] [--effort E]` | Give a brain to an agent (made when new) |
| `prepare` | Make or continue each brain's job folder (`brains/<brain>/`) from the project; a job made from other settings (a pixel size set after an earlier `prepare`) is remade while it holds no registration (`remade`), and refused once it does |

Images the user added in the window but put in no brain are the project's
`unsorted`: no agent registers them until `move` puts them in a brain.

A write made after someone else changed the file is refused with
`STALE_INPUT`: run the command again on the project as it now stands.

`langslice window` prints what the user is looking at in the LangSlice window
(its page and step, the project, the brain and section open, the sections on
screen: [file formats](../reference/file_formats.md#what-the-window-shows-langslicewindowjson)),
or `{"open": false}` when no window is open; `show` carries the same as
`result.window`. The window and `langslice project` do the same things to a
project, so anything the user can do there you can do here.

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
(`langslice.open_job`: every tool as a method), that `help(langslice)` says
where to find every class and function a script uses and that the job folder's
`AGENTS.md` ends with worked examples, that its `ENGINES.md` says what each engine is for and what its paper and LangSlice's tests
found, the
registrations `job.section(name)` makes and `job.write` writes, that the tools and
the scripts see each other's writes, that pictures are files, that a long
script runs in the shell's background mode, the machine (cores, memory and the
GPU, and that GPU code of its own runs inside `langslice.gpu_turn` to share
the GPU queue) and where its files go (`scripts/`, `scratch/`). Run `launch` again for each launch: it
reflects the job as it stands.

The engines (Elastix, FireANTs, SPOmiAlign, DeepSlice) are
no tools: a script calls them as `langslice.engines.*` and writes their
registrations with `job.write`.

## The fresh-eyes review

When the project asks for it (`review`, the window's **Review each brain with
fresh eyes**), `langslice project FOLDER launch` prints `result.review`: the
reviewers' `model`, `effort` and `role` (`review`), the most `rounds` a brain
gets, and `critique`, each brain's prompt for a reviewer that did not register
it. That reviewer opens the brain with `start_job`, looks with `show_stack`,
`look`, `zoom` and `status`, changes nothing, and answers with the problems,
worst first. After the brain's agent fixes the worst one, a second reviewer
judges each changed section from a blind pair, and only what the fix wins
stays:

| Command | What it does |
|---|---|
| `snapshot` | Save every section's position, cutting angles, orientation, transform and deformation to `scratch/review/snapshot-<time>.json`, before the fix (`result.snapshot`) |
| `compare SNAPSHOT` | Draw each section that differs from the snapshot twice, the `look` overlay as it stands and as the snapshot held it, without captions, as `<section>-A.png` and `-B.png` in `scratch/review/pairs-<time>/`, the order of each pair chosen at random (`result.pairs`); `result.judge` is the judging reviewer's prompt, `result.key` which letter is the section as it stands (for the main session alone), `result.unchanged` the sections the fix left alone. Writes nothing to the job |
| `put-back SNAPSHOT SECTION ...` | Put those sections back as the snapshot held them, as one write their histories list (`put_back`); a section whose snapshot deformation is no longer in the job folder is refused on its row |

The register-brain skill holds the round: critique, snapshot, the fix, compare,
judge, put-back, at most `rounds` times.

## Maps and cell coordinates

`export_maps()` writes the job's maps from its present state, submitted or not
(`submit` writes no maps). When the job has cell maps, it writes
`sections/<name>/cells_ccf.csv`: every cell of every channel with its atlas
micrometres and region, and `fitted_on`, whether a fit of the section's
current registration read an image made from that channel. The reply's
`circular` names the sections and channels where that is so (counting those
cells is circular), and `cells_skipped` the sections and channels with no
cells written. It can take minutes: a harness that ends commands left running
past its timeout ends the call; run it in the harness's own background mode
where it has one.

## Replies

Stdout contains one JSON envelope; diagnostics go to stderr:

```json
{"ok":true,"result":{"status":"ok"},"artifacts":[],"warnings":[],"next":[]}
```

`result` contains the reply. `artifacts` lists absolute file paths and kinds.
A failed call has an `error` with a `code` and a `message` that says what to do
next (an unknown argument's message ends with the command's usage).

| Exit code | Meaning |
|---|---|
| 0 | Successful call |
| 2 | Invalid command, arguments, section or job path |
| 3 | Job refusal or write-lock timeout |
| 4 | Internal error |

A coding agent that writes its own method (an affine, a displacement field, an
outside engine's answer) puts its result into the job as a registration through the library's
`job.write` (`help(langslice)`); the job folder's
card points to it.

The library caps no pictures per call: `look`, `make_image` and the change
tools save and return every picture they draw. (MCP keeps four pictures per
call.)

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
python (making `env/` first when it is missing), and `python -c CODE` runs a
line of code with it. A relative SCRIPT that is not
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
inline image data replaced by its size.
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
Each gives the coding agent one registration role, an agent file in the
connector:

| Role | Tools |
|---|---|
| `register` | LangSlice's MCP tools, and a shell and file tools for scripts of its own with the `help(langslice)`, run with the job's own Python. The Claude Code and Antigravity plugins ship the MCP server; for Codex the plugin's `setup` skill writes it into Codex's `config.toml` with `[features] mcp_tool_list_changed = true`, so the job's tools appear after `start_job`. The server holds every brain the agent was given |

