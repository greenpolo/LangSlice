# LangSlice

LangSlice registers histology section images to BrainGlobe atlases. An agent
(or a script) orders the sections, places each at its atlas position and
cutting angles, aligns it in plane, and optionally fits a deformation.
The command is `langslice`, the
package `src/langslice/` (imports are `langslice.*`). This file and each
package note is an `AGENTS.md`; the `CLAUDE.md` beside it holds only
`@AGENTS.md`, so Claude Code reads the same text
(`tests/repo/test_markdown_files.py` checks it).

## Layers

`cli > mcp | gui > verbs > engines > job > core > runtime`: a layer
imports only the layers below it, and the two ways in of the second level
never import each other. Domain code (`runtime`, `core`, `job`, `engines`)
never imports the `mcp` SDK.
import-linter enforces this
(`[tool.importlinter]` in `pyproject.toml`, run by `lint-imports` here and in
CI) with no exceptions: a violation is fixed by moving code. The script
API is re-exported by `langslice/__init__.py` (`langslice.LIBRARY` lists its
names).

| Package | Role |
|---|---|
| `core/` | the science and the stack's shapes: `stack/` (the stack, its sections and the stored deformation records), `geometry/` (images, transforms, fields, the arithmetic of fits), `atlas/`, section files and renders, pictures, maps; `refusal.py` |
| `job/` | the `Job` and its folder: state, checkpoint, inputs, exports; the project file (`project.py`); `settings/` (`JobSpec`); the operations on a job (`run.py`, `changing/`, `looking/`, `submit.py`, `landmarks.py`); and what a script works with: `Section`, `Atlas`, masks, pictures, `Registration` and writes |
| `engines/` | every registration engine: one module where it is small (`elastix.py`, `fireants.py`, `landmarks.py`), a folder where it is big (`deepslice_fit/`, `spomialign_fit/`, each named apart from its call); what they share in a module of its own beside them; scripts call them as `langslice.engines.<name>` |
| `verbs/` | every agent tool, one module each (a function of a `Run`, its docstring its description); the tools, the ones MCP serves and the wrapper every call goes through (`tools.py`), opening a job (`jobs.py`), the job statement (`descriptions/`), lean replies, the call log and the job folder's reference card; the script door (`handle.py`: `open_job`, `create_job`) |
| `mcp/`, `gui/` | the ways in: the MCP server and the LangSlice window |
| `cli/` | the `langslice` command: `mcp`, `gui`, the `job` group for coding agents (`cli/job/`) and `project` (`cli/project.py`) |
| `runtime/` | the machine's CPU and GPU slots (`slots.py`), where a task runs: the engine service, threads or worker processes (`executor.py`), machine facts, the monitor, file writes; imports nothing of LangSlice's |
| `examples/` | scripts made from what agents rebuilt on every brain (contact, depth and candidate sheets); they use only the script API and nothing imports them |

`connectors/` holds what is installed into someone else's program: the
`claude-code/`, `antigravity/` and `codex/` plugins. `packaging/` holds the
wheel's audit, the build and PyPI release steps (its `README.md`) and the
connector skills' generator.

## Rules that hold in the code

- Every way in goes through one job folder (`<images>/langslice/`) and its
  verbs: the agent CLI, the library
  (`langslice.open_job`, `create_job`) and MCP. A door translates; it holds no
  registration logic.
- A project (`job/project.py`, `langslice-project.json` in a folder the
  person chose) groups an experiment's brains, the agents that register them
  and what they are asked. Each brain is a job folder in `brains/<brain>/`
  whose settings list its image files where they are (`JobSpec.images`);
  each agent works from `agents/<agent>/`. The window and `langslice project`
  both edit the file, each write checked against the revision it was read at.
  One MCP server holds every brain its agents opened; each tool takes
  `brain`. What the person asks reaches the agents as instructions in the
  launch prompt.
- The tasks `position`, `transform` and `nonlinear` in `JobSpec.tasks` say
  what is asked of the agent; a task left out takes its answer from
  `JobSpec.inputs` (what is known per section). Every run has every tool, and
  nothing refuses a write for what the person wants kept: restrictions are
  instructions, sentences of the job statement with their reason (a task
  left out, `JobSpec.facts`, a project's instructions). Nonlinear needs a
  linear placement first.
- A tool is one function in `verbs/` and one row of `verbs/tools.py`'s `TOOLS`;
  every run has every tool. MCP serves only the tools that read; every write
  is a script's.
  There is no text macro language and no `tool:option` switch.
- A script (`langslice.open_job`) reads the job through `job.atlas`,
  `job.sections` and `job.section(name)`, makes changes as `Registration`s
  (from a section) and writes job state only through `job.write` and
  `job.add_layer`.
- A write sets the state's fields and saves the files of what it changed
  (`stack.json` and one `sections/<name>/section.json` per section,
  `job/stack_files.py`) once, as the outermost `Job.writing` block ends; there
  is no history, undo or folder lock. A folder made by 0.3 holds `state.json`,
  read once and never deleted.
  `registration.json` (written at submit and by `export_maps`), pictures and
  maps are derived from it and never read back. A write that replaces a
  section's deformation deletes the replaced record unless a review snapshot
  names it; opening a job folder deletes nothing.
- A refusal is `RefusedError(message, **facts)` (`core/refusal.py`), one error
  type with no codes; each door converts it once. The message says what was
  wrong and what to do next.
- Positions are atlas millimetres from the anterior edge of the volume; axis
  conventions are in `core/space.py`; coordinate contracts are in
  `docs/reference/file_formats.md`.
- ABBA, QuickNII, VisuAlign, DMC-BrainMap and QuPath are file exports:
  LangSlice writes the file and the program opens it. Nothing drives another
  program live. Slides and QuPath projects come in as files too: each section
  is converted to an OME-TIFF in the project's (or job folder's) `converted/`
  when it is added (`job/converting.py`), and everything after reads that file.
- Pictures are drawn from layers (`core/pictures/canvas.py` `PlacementLayers`,
  `placement_layers`) and every picture's pixels are placed through one
  `Frame` (`core/pictures/frame.py`). The core returns a picture, never encodes
  one; the doors package it.
- LangSlice makes no tissue mask: a fit, search or start compares a mask only
  where the caller passes one (a bool or 0..1 array on the section's fixed
  image grid), and only a method that needs one itself (the
  EM weights of LDDMM) builds its own.
- Judge image output by looking at it: open the raw output, describe what is
  anatomically right and wrong, and report a disagreement between the picture
  and a metric as a finding. Metrics are secondary diagnostics.
- The window's rules are in `src/langslice/gui/AGENTS.md`.
- Names use image registration's own terms, as ANTs, ITK and the
  registration literature use them: fixed and moving image, fixed (reference)
  image space, transform, affine, displacement field, initial transform,
  resample, warp, metric, label image, Jacobian determinant, folding. A name
  is never coined where the field has one; a LangSlice-only idea (a section's
  placement) gets a plain name that says what it is.
- ruff (100 columns), basedpyright (standard mode) and import-linter run with
  no baseline: a finding is fixed in the code, never waived and never answered
  with a new lint rule where the design is what is wrong.
- No code comments and no waivers (`tests/repo/test_no_comments_or_waivers.py`, over
  `src/langslice` and `tests`): only docstrings stay. A name says what a line
  or a constant is, the docstring says why. A `# noqa`, `# type: ignore`,
  `# pyright: ignore`, `# pragma` or `# fmt` switch is never added: the code is
  changed until the tool has nothing to report. A comment is not replaced by a
  paragraph: related constants are grouped in a frozen dataclass whose
  docstring explains them and whose field names carry the unit and the meaning.
- A bad abstraction is fixed at its root, not lived with through a wrapper.
  When a clean result needs a refactor, do it or say so. When a new path
  replaces an old one, the old one is deleted; old job folders still open.
- One definition of each thing (one settings model, `JobSpec`; one atlas
  loader, `load_atlas`). A typed object crosses a function boundary, not a
  `dict[str, Any]`, and untrusted input is checked once, where it enters.
  Objects are composed, not split into mixin base classes. A call's known
  exceptions are caught by name.
- Names are plain words with the unit in them (`spacing_um`, `timeout_s`). A
  docstring says what a caller needs and nothing about history.
- No Markdown file is written unless the owner asked for that file: no notes,
  plans, summaries or reports in the repository. The allowed kinds are listed
  in `tests/repo/test_markdown_files.py`, which fails on any other; a new kind is
  added there only on the owner's word.
- Markdown states what the code does now, without plans or history, and is
  literal to the code: a behavior change updates the relevant page in `docs/`
  in the same change. Do not document or commit `_local/`, `references/`,
  `out/` or `archive/`.
- The connectors' skills (`register-brain`, `setup`) are for the main
  session and exist per connector, since each host installs a plugin by
  copying its folder. Every `register-brain` is written from one source,
  `connectors/register-brain.SKILL.md.in`, with each host's differences as data
  in `packaging/connector_skills.py`: edit those and run it
  (`tests/repo/test_connector_skills.py` fails on a stale copy). The
  registration agent loads no skill: what it needs is in the launch prompt
  (`verbs/descriptions/`).
- Debug output: `<job folder>/logs/events.jsonl` is the one record of a run:
  every tool call on every door is a `tool_start` / `tool_end` line and every
  agent CLI command a `call` line.

## Docs

`docs/` is built by Sphinx with MyST (`docs/conf.py`, warnings are errors). The
site is the bare minimum a user needs: `index.md`, `getting-started/install.md`,
`register.md`, `abba.md`, `tools.md`, `troubleshooting.md` and the integration
pages. The reference for agents and developers stays in the repository, read on
GitHub and left out of the site (`exclude_patterns`): `docs/agents/`,
`docs/reference/` (`tools.md`, `settings.md`, `file_formats.md`) and
`docs/developers/` (`architecture.md`, `gui.md`).
A site page links to them by their GitHub address. `README.md` and
`CONTRIBUTING.md` are for people.

Installation and setup are written for Claude Code, Antigravity and Codex.

## Environment and checks

The project environment is a uv venv at `.venv` (Python 3.11) at the versions in
`uv.lock`. `--torch-backend=auto` installs the CUDA build of torch that fits
the GPU (PyPI's torch on Windows is CPU-only):

```bash
uv venv --python 3.11 .venv
uv export --frozen --extra dev --no-hashes --no-emit-project -o "$TMP/langslice-lock.txt"
uv pip install -r "$TMP/langslice-lock.txt" --torch-backend=auto
uv pip install --no-deps -e .
```

On Windows, long paths must be on (`LongPathsEnabled`) and Developer Mode lets
the tests make symlinks.

```bash
uv run python -m pytest
uv run python -m ruff check .
uv run python -m ruff format --check .
uv run python -m basedpyright
uv run lint-imports
```

`pytest` runs the everyday tests, about a minute on six workers (`-n 6`). The
tests that fit an engine or search on the GPU are marked `slow` and left out;
`uv run python -m pytest -m slow` runs them (the real-atlas tests of
`tests/real` among them, which need `allen_mouse_25um` installed). A pull
request is gated by lint and the everyday tests on Linux and Windows, from a
cached environment (`.github/workflows/tests.yml`). The slow tests, in four
shards, and the real-tissue tests run nightly and by hand
(`.github/workflows/engine-tests.yml`), never as a merge gate. The wheel
builds (`.github/workflows/package.yml`) run nightly, on `main` and on a pull
request that changes the packaging.

A change that alters pictures or model-facing text is also checked by running
a real brain and looking.
