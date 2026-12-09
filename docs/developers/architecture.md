# Architecture

LangSlice is one Python package in `src/langslice/`. Its interfaces share a
job and the same operations. The root `AGENTS.md` (which `CLAUDE.md` beside it
imports) holds the rules a change must keep.

## Layers

Dependencies flow downward: `cli` → `mcp` | `agent` | `gui` | `handle` →
`toolbox` → `engines` → `library` → `tools` → `job` → `core` → `runtime`. The
four ways in of the second level never import each other. `providers` sits
beside the layers and imports `core` and `runtime` only. Import-linter enforces
the boundaries without exceptions, and nothing reaches a higher layer at run
time by importing a module by name.

| Package | Responsibility |
|---|---|
| `cli` | The `langslice` command: `linear run`, `mcp`, `gui`, `session-end`, and the `job` group for coding agents (`cli/job/`) |
| `mcp` | The MCP server a coding agent's host runs |
| `agent` | LangSlice's own ADK agent (`langslice linear run`), the fixed loop benchmarks compare models with |
| `gui` | The LangSlice window (`langslice gui`) |
| `handle` | The script handle: `langslice.open_job`, `create_job` and the job's tool methods |
| `toolbox` | Every tool bound to its operation (`catalog.py`), a run's tools built over its job (`build.py`, `jobs.py`), the engines' and plugins' tools (`plugin_tools.py`), the tools MCP serves and the job folder's reference card |
| `engines` | Every registration engine, one package each (Elastix, FireANTs, landmarks, DeepSlice, STalign, SPOmiAlign, emlddmm, stackfit): the engine call, the fit, its tool and the call a script makes |
| `library` | What a script and a tool plugin work with: `Section`, `Atlas`, masks, pictures, `Proposal`, writes and the `ToolContext`; `plugin_api.py` lists the names a plugin imports |
| `tools` | Operations on a job; the call pipeline every way in runs a tool through (`pipeline.py`); the shared declarations and the job statement (`descriptions/`) |
| `job` | Job folder, checkpoint, undo history, inputs, submit gates and exports (`exports/`: QuickNII and VisuAlign, ABBA, DMC-BrainMap, `registration.json`); the job's settings (`settings/`: the form `JobSpec`, the table of every setting, what is frozen, the tool table, the tools a job has on) and the tool plugins it loads (`plugins.py`) |
| `core` | The science and the stack's shapes: the stack and section state (`stack/`), geometry, atlas access, the section files and images (`sections/`), pictures, a registration's transforms, deformations and landmarks as stored and the arithmetic on them (`fits/`), maps; of a job's settings it reads only the few the workspace carries (`ImageSettings`) |
| `runtime` | Processes, worker pools, the engine service, the GPU queue, machine facts and file writes; imports nothing of LangSlice's |
| `providers` | Model access, keys and the user's settings file, beside the layers; receives no task logic |

`runtime`, `core`, `job`, `tools`, `library` and `engines` import no provider or model SDK.

A call that cannot be done raises one exception, `Refused` (`core/refusal.py`),
with a code from the twelve of the `RefusalCode` enum (each with its
meaning), a message that says the specific reason and what to do next, and the
facts behind it; nothing is written for
it. The core, the job and the tools raise it, and each interface turns it into
its own answer once: the tool reply `{"status": "error", "error": code, ...}`,
the agent CLI's envelope with its exit code, the MCP text block, the
library's reply. A plugin raises the same `Refused`. `connectors/` contains code installed in another
program: the Claude Desktop, Claude Code, Antigravity and Codex setups.

## One job through every interface

An interface creates a `JobSpec` or opens saved settings, then calls
operations on a `Job`. Every setting is one field of
`JobSpec` (`job/settings/spec.py`, a frozen Pydantic model): its
name, type, default, checks, description and the commands' metadata. The
commands' flags are derived from the fields (`job/settings/walk.py`,
`job/settings/flags.py`), the agent CLI's `schema init` lists those flags,
the `job.json` reader is the model's validation and the LangSlice window's
prompt generator spells its flags from the same walk. The job hands the core only the settings it reads, as
an `ImageSettings` value on the workspace (atlas, plane, preprocessing, the
host's pixel sizes and channel names, the picture level).

`job/settings/tool_table.py` lists the tools, their options and what each
needs, and `toolbox/catalog.py` binds them to the operations and decides tool
availability; each tool's description is data in `tools/descriptions/`
(one module per tool family), which `render.py` lays out for every door. Tasks remove whole registration tools, a job's `disabled`
list removes single tools and options, and viewing and image tools remain
available otherwise. Model-facing text that names a tool or an option is
built for the job's tools (`ToolsOn`, `job/settings/tools_on.py`). See [tools and options](../reference/tools.md).

Every engine is one package of `engines/`, all of it there: the engine call,
the fit, the agent's tool and the call a script makes
(`langslice.engines.elastix`, `fireants`, `spomialign`, `stalign`, `emlddmm`,
`deepslice`); `engines/stackfit/` holds the pieces for fitting a whole stack
at once and `engines/_shared/` what the engines share. A deformation as
LangSlice stores it, and how a field or a map becomes one, stays in
`core/fits/`. The Elastix affine, FireANTs SyN and the landmark triangulation
are native tools of the catalog; the other engines' tools are rows of the
tool table (`ToolDef.engine`), which are the one declaration of each tool:
the engine builds the `ToolSpec` from the row (`engines/_shared/declared.py`),
is written against the [plugin API](plugins.md) and is loaded for a run that
has one of them. Code copied from other labs
(STalign, emlddmm) is `src/langslice/_vendor/`, kept as published. A job can also load tools of the user's own: `JobSpec.plugins` names
modules whose tools join the toolbox. `core/plugins.py` holds the plugin types and
`job/plugins.py` loads a plugin by its `module:factory` reference (as it loads
the in-tree engines' tools, which are named the same way), checks its tools and
keeps the loaded ones, which `job/settings/tool_table.py` (`tools_for(spec)`)
and `toolbox/catalog.py` (`verbs_for(spec)`) merge with the native tables for
that spec; `toolbox/plugin_tools.py` gives each handler a context
(`library/context.py`) that writes through the same operations, and builds
their declarations and provenance. The native tables are unchanged, and a job without plugins has
none of this in any declaration, reply or picture.

`state.json` is the checkpoint; every write appends a line to the history of
each section it changed (`sections/<name>/history.jsonl`, `job/steps/history.py`),
records one undo step in `history/undo.json` (the line each section held
before it), and rewrites the derived `registration.json` once, as the write's
hold of the job folder's lock ends. Undo, redo and a written history entry put
lines of a section's history back on it; a deformation record no line names
is deleted. Source images remain immutable. Processes
share a file lock and reload changed state before calls; a read never waits
for another process's writer and reads the state as that process last saved
it; within one process a read waits only for a thread that is writing. Each agent CLI
call is a process of its own. Within one process the calls an agent makes
together run together: reads side by side, each write alone
(`job/folder/lock.py`); long operations (the fits, the plane searches,
`make_image`, the placement engines) compute outside the lock beside the
other calls, then validate their inputs before applying; conflicting section
results are refused as `STALE_INPUT`. A write that waits five minutes for
another process's writer is answered `BUSY` on every interface, with nothing
written.

`submit` validates the enabled tasks and writes the QuickNII and VisuAlign
exports; the per-section maps are written only by `export_maps` (CLI and
Python), with or without submission. The [file contract](../reference/file_formats.md)
is independent of which interface produced the registration.

## Atlas cache

BrainGlobe keeps the atlases it downloads in `~/.brainglobe`. LangSlice keeps
two volumes it derives from an atlas in `~/.langslice/atlas-cache/`, one
folder per atlas name and version: the template's cubic spline coefficients,
from which every tilted template plane is sampled, and the annotation as
indices into its sorted region ids, from which every tilted label plane is
sampled. The first run on an atlas builds them (about 1.6 GB for
`whs_sd_rat_39um`, 0.4 GB for `allen_mouse_25um`); later processes open them
memory-mapped, which takes about 5 s off the start of a run on an angled rat
stack and off every `langslice job` call that draws a tilted plane. Planes
sampled from the cache are identical to planes sampled without it.

The cache also keeps the atlas brain's volume (from which `brain_scale` is
read), so opening a job no longer reads the whole annotation, and a mark of
when BrainGlobe last checked each atlas for a newer version: within a day of
that check a process opens its local copy without asking the network. With
those and the bytecode below, `open_job` on a mouse job takes about 2 s
instead of 5 s on the lab PC.

A coding agent's shell often sets `PYTHONDONTWRITEBYTECODE`, so every script
compiled LangSlice, torch and BrainGlobe from source again. The first
`langslice job FOLDER env`, `python` or `launch` of a LangSlice build starts
`python -m compileall` on LangSlice's environment in a process of its own
(once per build, marked under `~/.cache/langslice/`); Python reads that
bytecode without writing any. `LANGSLICE_COMPILE=off` skips it.

`LANGSLICE_ATLAS_CACHE` names another folder, or `off` turns the cache off.
Atlases of more than 500 million voxels, such as `allen_mouse_10um`, are not
cached. A cache folder that cannot be written, or a damaged file, is never an
error: the volume is computed in memory, and a damaged file is rewritten. A
new BrainGlobe version of an atlas gets a new folder; old folders can be
deleted at any time.

## Verification and diagnostics

The tests cover the layer contracts (`tests/repo/test_import_layers.py`), the
import graph, the state records, the rules on comments and Markdown files, the
connectors' skill copies and one registration from start to export on a
small synthetic brain (`tests/tools/test_smoke.py`); it pins no pixel and no
wording. Picture changes are reviewed by looking at them. Image correctness
requires inspecting raw output and fitted anatomy, not only metrics.

[Agent traces](builtin.md#logs-and-credentials) record calls and results.
`LANGSLICE_ADK_CAPTURE_REQUESTS_DIR` additionally writes redacted ADK request
captures. Credentials belong to user settings, not job or ABBA project files.
