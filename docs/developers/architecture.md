# Architecture

LangSlice is one Python package in `src/langslice/`. Its interfaces share a
job and the same operations. The root `AGENTS.md` (which `CLAUDE.md` beside it
imports) holds the rules a change must keep.

## Layers

Dependencies flow downward: `cli` → `mcp` | `gui` → `verbs` →
`engines` → `job` → `core` → `runtime`. The two ways in of the second level
never import each other. Import-linter enforces the boundaries without exceptions,
and nothing reaches a higher layer at run time by importing a module by name.
The script API is re-exported by the package itself (`langslice/__init__.py`,
its names listed in `langslice.LIBRARY`).

| Package | Responsibility |
|---|---|
| `cli` | The `langslice` command: `mcp`, `gui`, `window`, `session-end`, and the `job` and `project` groups for coding agents (`cli/job/`, `cli/project.py`) |
| `mcp` | The MCP server a coding agent's host runs |
| `gui` | The LangSlice window (`langslice gui`) |
| `verbs` | The script door (`handle.py`: `langslice.open_job`, `create_job` and `JobHandle`, whose methods are the tools, each answering a typed reply); the tool names and the one context manager every call goes through (`events.py`); the launch prompt and job statement (`prompt.py`); the job folder's reference card, its worked examples and its `ENGINES.md` (`reference_card.py`) |
| `engines` | Every registration engine: one module where it is small (`elastix.py`, `fireants.py`, `deepslice_fit.py`), a folder where it is big (`spomialign_fit/`); what they share beside them (`registration.py`, `estimates.py`) |
| `job` | The `Job` and its folder: checkpoint, inputs, submit and exports (`exports/`: QuickNII and VisuAlign, ABBA, DMC-BrainMap, QuPath, `registration.json`), imports (`imports/`: registrations made elsewhere, QuPath projects) and the slides converted when images are added (`converting.py`); the job's settings (`settings/`: the form `JobSpec`, the table of every setting, the tool table); the operations on a job (`run.py`, `changing/`, `looking/`, `submit.py`, `landmarks.py`); and what a script works with: `Section`, `Atlas`, masks, pictures, `Registration` and writes |
| `core` | The science and the stack's shapes: the stack and section state and the stored deformation records (`stack/`), geometry with the transform and field arithmetic (`geometry/`), atlas access (`atlas/`), the section files and images (`sections/`, the slide readers and the OME-TIFF writer in `slides.py`), pictures, maps; of a job's settings it reads only the few the workspace carries (`ImageSettings`) |
| `runtime` | The machine's slots (`slots`), where a task runs: the engine service, threads or worker processes (`executor`), machine facts and file writes; imports nothing of LangSlice's |

`runtime`, `core`, `job` and `engines` import no MCP SDK.

A call that cannot be done raises one exception, `RefusedError` (`core/refusal.py`),
with a message that says the specific reason and what to do next, and the facts
behind it; nothing is written for it. The core, the job, the engines and the verbs
raise it, and each interface turns it into its own answer once: the tool reply
`{"status": "error", "message": ..., ...}`,
the agent CLI's envelope with its exit code, the MCP text block, the
library's reply. `connectors/` contains code installed in another
program: the Claude Code, Antigravity and Codex plugins.

## One job through every interface

An interface makes a new job's `JobSpec` with `JobSpec.make` (`create_job`,
the MCP server and a project's brains alike: absolute
folders, the supplied inputs read once, the default tasks, a registration
file's clashes refused) or opens saved settings, then calls operations on a
`Job`. Every setting is one field of
`JobSpec` (`job/settings/spec.py`, a frozen Pydantic model): its
name, type, default, checks and description. The `job.json` reader is the
model's validation. The job hands the core only the settings it reads, as
an `ImageSettings` value on the workspace (atlas, plane, preprocessing, the
host's pixel sizes and channel names).

The workspace reads a section's working copy as its raw channel planes
(`Workspace.section_channels`); `preprocessed` is computed from them. Whatever
needs the working copy's size, or the file pixels one of its pixels spans, asks
`Workspace.working_size`, which reads them from the image file's header and
decodes nothing.

A workspace keeps in memory the channel planes it read last
(`channel_cache`), within a sixteenth of the memory free when one is added
(`PLANES_MEMORY_SHARE`; 16 GB when the system does not say how much is free). The one
read last is always kept, and a section dropped is read from its file again.
The window keeps eight.

`verbs/events.py` names the tools (`ToolName`), the ones that write
(`WRITING_TOOLS`), the ones MCP serves (`SERVED`: the two that read, `look` and `status`) and the one
context manager every call goes through (`tool_call`: the job's read or write
block and the `tool_start` and `tool_end` lines). Each tool is a method of
`JobHandle` (`verbs/handle.py`), its docstring its description and its
signature its arguments, as `help(job.TOOL)` and the MCP listing show them; it
answers a typed reply (a frozen dataclass with its saved `pictures`). A script's
call raises a refusal and an MCP call answers with it: the MCP door checks its
arguments once, against a pydantic model per tool (`mcp/server.py`). The lines
of `logs/events.jsonl` are one pydantic union on `kind`
(`job/folder/events.py`), written by every door and read by the window. Every run has every tool: the tasks say what is
asked, and what the person wants left alone reaches the agent as an
instruction in the job statement, never as a tool taken away or a write
refused. See [tools and options](../reference/tools.md).

Registration is four public stages: the fixed image (`section.image`), the
moving image (`job.atlas.reslice`), `method.register(...)` (a
`RegistrationResult`, `core/geometry/registration.py`) and
`section.registration_from(result, plane)`; `engines/registration.py`
(`langslice.register`) only orders them. Elastix and FireANTs are methods
on them (`engines/elastix.py`, `engines/fireants.py`); the
other engines are one package of `engines/` each, the engine call and the
call a script makes (`langslice.engines.spomialign`,
`deepslice`). A deformation as LangSlice stores it is `core/stack/`
(`deformable_record.py`, which also builds one from a field or a map, and
`record_store.py`), the arithmetic of stored fields
`core/geometry/warp_fields.py`, and what older versions saved is read once by
`core/stack/legacy.py`. The landmark pairs (`job/landmarks.py`, stored in
`core/stack/landmarks.py`, drawn by `core/pictures/landmarks.py`) are the one
deformation with tools in the tool table (`set_landmarks`,
`landmark_triangulation`); the engines are calls a script makes and writes with
`job.write` (see `help(langslice)`). A script's sections
(`job/section.py`) write through the same operations the tools use.

The state is `stack.json` (the stack's atlas, plane, interval breaks, notes and section
ids) and one `sections/<name>/section.json` per section (`job/stack_files.py`), saved
once as the outermost write block (`Job.writing`) ends, each file only when its content
changed; the derived `registration.json` is written at submit and
by `export_maps`. A write that replaces a section's deformation deletes the
replaced record unless a review snapshot names it (`job/stack_files.py`).
Source images remain immutable. Processes
share no lock: each file is replaced whole, a write block first rereads the files
another process saved since, and of two processes that save the same section the
later save stands; a read never waits for another process. A folder made by 0.3
holds its state in `state.json`: it is read as it stands, the first save writes the
new files beside it, and it is never deleted. Each agent CLI call is a process of its
own. Within one process the calls an agent makes together run together: the job's
state is never changed in place, so reads run side by side on the state last
published, and each write holds the job's one lock, works on its own copy and
publishes it when its block ends with a commit made in it (`job/job.py`); long operations (the engines' fits,
`export_maps`) compute outside the write block beside the other calls,
then validate their inputs before applying; conflicting section results are refused as
stale.

`submit` ends the run and writes the QuickNII and VisuAlign exports; the per-section maps are written only by `export_maps` (CLI and
Python), with or without submission. The [file contract](../reference/file_formats.md)
is independent of which interface produced the registration.

## Atlas cache

BrainGlobe keeps the atlases it downloads in `~/.brainglobe`. LangSlice holds
an open atlas as one `BrainAtlas` (`core/atlas/atlas.py`): its facts, a reader
of its volumes, and what it derives from them, each built once per process
(its region table, axes and ontology as properties, every volume through
`BrainAtlas.volume`). It keeps the atlas's whole volumes and what it derives
from them in `~/.langslice/atlas-cache/<atlas>_v<version>/format2/`, each a
`.npy` file read memory-mapped: the template, annotation, hemispheres and
additional reference images as BrainGlobe reads them, the template's (and any
image's) cubic spline coefficients, from which every tilted picture of it is
sampled (`core/atlas/planes.py`), the borrowed Nissl, each image's brightest
voxel, the ids the annotation holds and the atlas brain's volume (from which
`brain_scale` is read). The spline coefficients and the borrowed Nissl are
written straight into their files (`BrainAtlas.written`) when the disk has room
for them, so a 10 um atlas's copy is never whole in memory. The first process
that needs one builds it; later processes open it, so a look at a tilted plane
or `open_job` reads only the planes it needs. Planes sampled from the cache are identical to planes sampled
without it. BrainGlobe never checks for a newer version: a process opens its
local copy without asking the network. `LANGSLICE_ATLAS_CACHE` names another
folder, or `off` keeps nothing.

The cache keeps each atlas's facts as well (`<atlas>.json`: its name,
orientation, resolution, shape and metadata, its region table without the
meshes, and the names of its additional reference images), written by the
process that loads the atlas through BrainGlobe. While the atlas's source
files are unchanged a process opens the atlas from those facts and the
cached volumes without importing `brainglobe_atlasapi`, which takes about
1.5 s and 100 MB off every process that opens an atlas. The facts are read
only while BrainGlobe's configuration file, the atlas's manifest and
terminology files and the list of its installed versions are as they were
when the facts were written; after any change, and for a cache an older
LangSlice wrote, BrainGlobe loads the atlas again. BrainGlobe's own object is
made, and `brainglobe_atlasapi` imported, only to read a volume that is not in
the cache yet; it is let go once the volume is.

A coding agent's shell often sets `PYTHONDONTWRITEBYTECODE`, so every script
compiled LangSlice, torch and BrainGlobe from source again. The first
`langslice job FOLDER env`, `python` or `launch` of a LangSlice build starts
`python -m compileall` on LangSlice's environment in a process of its own
(once per build, marked under `~/.cache/langslice/`); Python reads that
bytecode without writing any. `LANGSLICE_COMPILE=off` skips it.

`LANGSLICE_ATLAS_CACHE` names another folder, `off` turns the cache off, and `on` is the default folder.
A volume LangSlice derives is built into its file (`built_volume`), 64 MB at a
time where it is copied, and is never held whole; a volume that cannot be
saved (the cache off, or a write that fails) is computed in memory by every
process that needs it. A whole volume read from BrainGlobe is held twice while
BrainGlobe reads it (9 GB for the 10 um annotation).

A cache folder that cannot be written, or a damaged file, is never an
error: the volume is computed in memory, and a damaged file is rewritten. A
file a killed process was building stays as a `.tmp` file beside the others
and is never read. A new BrainGlobe version of an atlas gets a new folder;
old folders and `.tmp` files can be deleted at any time.

## Verification and diagnostics

The tests cover the import graph, the state records, the rules on comments and Markdown files and
one registration from start to export on a
slab of the Allen atlas kept in the repository (`tests/verbs/test_every_tool.py`); it pins no pixel
and no wording. Picture changes are reviewed by looking at them. Image correctness
requires inspecting raw output and fitted anatomy, not only metrics.

`logs/events.jsonl` records every call and its result
([file formats](../reference/file_formats.md)).
