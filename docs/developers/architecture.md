# Architecture

LangSlice is one Python package in `src/langslice/`. Its interfaces share a
job and the same operations. The root `AGENTS.md` (which `CLAUDE.md` beside it
imports) holds the rules a change must keep.

## Layers

Dependencies flow downward: `cli` → `mcp` | `agent` | `gui` → `verbs` →
`engines` → `job` → `core` → `runtime`. The three ways in of the second level
never import each other. `providers` sits beside the layers and imports `core`
and `runtime` only. Import-linter enforces the boundaries without exceptions,
and nothing reaches a higher layer at run time by importing a module by name.
The script API is re-exported by the package itself (`langslice/__init__.py`,
its names listed in `langslice.LIBRARY`).

| Package | Responsibility |
|---|---|
| `cli` | The `langslice` command: `linear run`, `mcp`, `gui`, `window`, `session-end`, and the `job` and `project` groups for coding agents (`cli/job/`, `cli/project.py`) |
| `mcp` | The MCP server a coding agent's host runs |
| `agent` | LangSlice's own ADK agent (`langslice linear run`), the fixed loop benchmarks compare models with |
| `gui` | The LangSlice window (`langslice gui`) |
| `verbs` | Every agent tool, one module each (its body over a `Run`); a run's tools built over its job (`build.py`, `jobs.py`), the call pipeline every way in runs a tool through (`pipeline.py`), the declarations and the job statement (`descriptions/`), lean replies, the call log, the tools MCP serves and the job folder's reference card; the script door (`handle.py`: `langslice.open_job`, `create_job` and the job's tool methods; `library_reference.py`: the job folder's `LIBRARY.md` and `ENGINES.md`) |
| `engines` | Every registration engine: one module where it is small (`elastix.py`, `fireants.py`, `landmarks.py`), a folder where it is big (`lddmm/`, `stackfit/`, `deepslice_fit/`, `spomialign_fit/`, `stalign_fit/`, `emlddmm_fit/`); what they share beside them, one module each (`candidates.py`, `stain.py`, `blocks.py`, `pixels.py`, ...) |
| `job` | The `Job` and its folder: checkpoint, write journal, inputs, submit and exports (`exports/`: QuickNII and VisuAlign, ABBA, DMC-BrainMap, QuPath, `registration.json`), imports (`imports/`: registrations made elsewhere, QuPath projects) and the slides converted when images are added (`converting.py`); the job's settings (`settings/`: the form `JobSpec`, the table of every setting, the tool table); the operations on a job (`run.py`, `changing/`, `looking/`, `submit.py`, `landmarks.py`); and what a script works with: `Section`, `Atlas`, masks, pictures, `Registration`, writes, exchange and the `ToolContext` |
| `core` | The science and the stack's shapes: the stack and section state and the stored deformation records (`stack/`), geometry with the transform and field arithmetic (`geometry/`), atlas access (`atlas/`), the section files and images (`sections/`, the slide readers and the OME-TIFF writer in `slides.py`), pictures, maps; of a job's settings it reads only the few the workspace carries (`ImageSettings`) |
| `runtime` | The machine's slots (`slots`), where a task runs: the engine service, threads or worker processes (`executor`), machine facts, the monitor and file writes; imports nothing of LangSlice's |
| `providers` | Model access, keys and the user's settings file, beside the layers; receives no task logic |

`runtime`, `core`, `job` and `engines` import no provider or model SDK.

A call that cannot be done raises one exception, `RefusedError` (`core/refusal.py`),
with a code from the ten of the `RefusalCode` enum (each with its
meaning), a message that says the specific reason and what to do next, and the
facts behind it; nothing is written for
it. The core, the job, the engines and the verbs raise it, and each interface turns it into
its own answer once: the tool reply `{"status": "error", "error": code, ...}`,
the agent CLI's envelope with its exit code, the MCP text block, the
library's reply. `connectors/` contains code installed in another
program: the Claude Code, Antigravity and Codex plugins.

## One job through every interface

An interface makes a new job's `JobSpec` with `JobSpec.make` (the commands'
job flags, `create_job`, `init` and a project's brains alike: absolute
folders, the supplied inputs read once, the default tasks, a registration
file's clashes refused) or opens saved settings, then calls operations on a
`Job`. Every setting is one field of
`JobSpec` (`job/settings/spec.py`, a frozen Pydantic model): its
name, type, default, checks, description and the commands' metadata. The
commands' flags are derived from the fields (`job/settings/walk.py`,
`job/settings/flags.py`), the agent CLI's `schema init` lists those flags,
and the `job.json` reader is the model's validation. The job hands the core only the settings it reads, as
an `ImageSettings` value on the workspace (atlas, plane, preprocessing, the
host's pixel sizes and channel names, the picture level).

The workspace reads a section's working copy (`Workspace.working_source`) to
make the section's opening `preprocessed` image. Whatever else needs the
working copy's size, or the file pixels one of its pixels spans, asks
`Workspace.working_size`, which reads them from the image file's header and
decodes nothing.

A workspace keeps in memory the working copies it read last and the channel
planes it read last (`source_cache`, `channel_cache`), each within a sixteenth
of this process's share of the machine's memory (`KeptImages`; the share is the
memory divided among the LangSlice processes that keep caches, 16 GB when the
system does not say how much it has). The one read last is always kept, and a
section dropped is read from its file again. The window keeps eight of each.

`job/settings/tool_table.py` lists the tools and what each writes, and
`verbs/build.py` binds them to the operations; each tool's description is
data in `verbs/descriptions/` (one module per tool family), which `render.py`
lays out for every door. Every run has every tool: the tasks say what is
asked, and what the person wants left alone reaches the agent as an
instruction in the job statement, never as a tool taken away or a write
refused. See [tools and options](../reference/tools.md).

Registration is five public stages: the fixed image (`section.image`), the
moving image (`job.atlas.reslice`), the caller's preprocessing (none by
default; LangSlice's steps `ResampleToSpacing`, `RescaleMovingIntensity`,
`MaskMovingImage`, `FootprintMasks`, `WindowFixedIntensity` and
`EdgeChannel` are in `engines/stain.py`, and `StainPreprocessing`
is those six in order; STalign's `SlideTissueLevels`, `AreaAverage` and
`SquaredDeviationChannel` are there too, and `StalignPreprocessing` orders them
after `MaskMovingImage`), `method.register(...)` (a
`RegistrationResult`, `core/geometry/registration.py`) and
`section.registration_from(result, plane)`; `engines/registration.py`
(`langslice.register`) only orders them. Elastix and FireANTs are methods
on them (`engines/elastix.py`, `engines/fireants.py`,
`engines/lddmm/engine.py`, LDDMM on `stackfit`'s velocity field); the
other engines are one package of `engines/` each, the engine call and the
call a script makes (`langslice.engines.spomialign`, `stalign`, `emlddmm`,
`deepslice`); `engines/stackfit/` holds the pieces for fitting a whole stack
at once. A deformation as LangSlice stores it is `core/stack/`
(`deformable_record.py`, `record_store.py`), how a field or a map
becomes one `record_build.py`, and a record's stored fields `record_fields.py`. The landmark pair (`set_landmarks`, `landmark_triangulation`) is the one
engine with tools in the tool table; the others are calls a script makes and
writes with `job.write` (see [the scripting library](library.md)). A script's context
(`job/context.py`) writes through the same operations the tools use.

`state.json` is the checkpoint; every write appends a line to the history of
each section it changed (`sections/<name>/history.jsonl`, `job/steps/history.py`),
and rewrites the derived `registration.json` once, as the write's
hold of the job folder's lock ends. A written history entry puts a line of a
section's history back on it; a deformation record no line names
is deleted. Source images remain immutable. Processes
share a file lock and reload changed state before calls; a read never waits
for another process's writer and reads the state as that process last saved
it; within one process a read waits only for a thread that is writing. Each agent CLI
call is a process of its own. Within one process the calls an agent makes
together run together: reads side by side, each write alone
(`job/folder/lock.py`); long operations (the engines' fits,
`make_image`, `export_maps`) compute outside the lock beside the
other calls, then validate their inputs before applying; conflicting section
results are refused as `STALE_INPUT`. A write that waits five minutes for
another process's writer is answered `BUSY` on every interface, with nothing
written.

`submit` ends the run and writes the QuickNII and VisuAlign exports; the per-section maps are written only by `export_maps` (CLI and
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
read), so opening a job does not read the whole annotation, and a mark of
when BrainGlobe last checked each atlas for a newer version: within a day of
that check a process opens its local copy without asking the network. With
those and the bytecode below, `open_job` on a mouse job takes about 2 s
instead of 5 s on the lab PC.

The cache keeps each atlas's facts as well (`facts/<atlas>.json`: its name,
orientation, resolution, shape and metadata, its region table without the
meshes, and the names of its additional reference images), written by the
process that loads the atlas through BrainGlobe. Within a day of BrainGlobe's
check for a newer version a process opens the atlas from those facts and the
cached volumes (`core/atlas/held.py`, `HeldAtlas`) without importing
`brainglobe_atlasapi`, which takes about 1.5 s and 100 MB off every process
that opens an atlas. The facts are read only while BrainGlobe's configuration
file, the atlas's manifest and terminology files and the list of its
installed versions are as they were when the facts were written; after any
change BrainGlobe loads the atlas again. BrainGlobe's own object is made, and
`brainglobe_atlasapi` imported, when something else is asked of the atlas:
`job.atlas.brainglobe`, a volume that is not in the cache yet, or a volume the
cache's disk has no room for.

A coding agent's shell often sets `PYTHONDONTWRITEBYTECODE`, so every script
compiled LangSlice, torch and BrainGlobe from source again. The first
`langslice job FOLDER env`, `python` or `launch` of a LangSlice build starts
`python -m compileall` on LangSlice's environment in a process of its own
(once per build, marked under `~/.cache/langslice/`); Python reads that
bytecode without writing any. `LANGSLICE_COMPILE=off` skips it.

`LANGSLICE_ATLAS_CACHE` names another folder, `off` turns the cache off, and `on` is the default folder.
An atlas of any size is cached, so a process holds none of an atlas's whole
volumes in memory: it reads the planes it needs from the memory-mapped files.
A volume is kept only where the cache's disk has twice its size free
(`core/atlas/disk_cache.py`, `Room`); one that is not kept is computed in
memory by every process that needs it. `allen_mouse_10um` (1.2 billion
voxels) takes about 20 GB for a job that draws its template and fits against
its Nissl: 4.8 GB each for the annotation, the float32 template and the
float32 Nissl, 2.4 GB each for the template, the Nissl and the annotation
indices, and 4.8 GB more for each image whose tilted planes are sampled (its
spline coefficients), 33 GB with both images' and the hemispheres. Building
all of it takes about two minutes. With them a look or an Elastix fit on that
atlas holds 1 to 2.5 GB; a process that computes them in memory instead (the
cache off, or no room on its disk) holds 11 GB for a look and more than 17 GB
for a fit.

The volumes LangSlice derives (the float32 copies, the annotation indices, the
borrowed Nissl, the spline coefficients) are built into their files
(`built_volume`), 64 MB at a time where they are copied, and are never held
whole. A whole volume read from BrainGlobe is held twice while BrainGlobe
reads it (9 GB for the 10 um annotation), once for each atlas version, and
BrainGlobe's object, which keeps every volume it read, is let go as soon as
the volume is in the cache. The cache keeps each image's brightest voxel too
(drawing an atlas plane asks for it), so one process reads the whole image
for it and the others read one number.

A cache folder that cannot be written, or a damaged file, is never an
error: the volume is computed in memory, and a damaged file is rewritten. A
file a stopped process was building stays under a temporary name and is
removed, six hours after it was last written, by the next process that
builds a volume of that atlas. A new BrainGlobe version of an atlas gets a
new folder; old folders can be deleted at any time.

## Verification and diagnostics

The tests cover the layer contracts (`tests/repo/test_import_layers.py`), the
import graph, the state records, the rules on comments and Markdown files and
one registration from start to export on a
slab of the Allen atlas kept in the repository (`tests/verbs/test_every_tool.py`); it pins no pixel
and no wording. Picture changes are reviewed by looking at them. Image correctness
requires inspecting raw output and fitted anatomy, not only metrics.

[Agent traces](builtin.md#logs-and-credentials) record calls and results.
`LANGSLICE_ADK_CAPTURE_REQUESTS_DIR` additionally writes redacted ADK request
captures. Credentials belong to user settings, not job or ABBA project files.
