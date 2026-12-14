"""The job folder's reference card: ``AGENTS.md`` and ``CLAUDE.md``, identical.

A coding agent (Claude Code reads ``CLAUDE.md``, Codex ``AGENTS.md``) that
opens a job folder reads this first: what the folder holds, which file is the
truth and which are derived, how to get atlas coordinates for a picture, the
CLI verbs, the Python import path and what a method
returns, and where the agent keeps its own files. Generated from code (the
verbs the job's run has, :func:`langslice.toolbox.catalog.enabled` with the
scripting verbs and their declarations, the job's own
transform cap), so it cannot drift from what the doors offer; written when a
job folder is created and rewritten whenever a LangSlice that would word it
differently opens the folder (:func:`write_card`). One screen: the details are
one command away (``langslice job FOLDER schema TOOL``).
"""

from __future__ import annotations

import logging
from pathlib import Path

import langslice
from langslice.job.folder.layout import JobLayout
from langslice.toolbox.catalog import VERBS, enabled
from langslice.toolbox.served import SERVED
from langslice.tools.descriptions.render import summary

logger = logging.getLogger(__name__)

CARD_FILES = ("AGENTS.md", "CLAUDE.md")
TOOLS_FILE = "TOOLS.md"


def card_text(layout: JobLayout) -> str:
    """The card for the job folder *layout* (see the module text)."""
    images = str(layout.image_folder) if layout.image_folder is not None else "the images"
    run = set(enabled(scripting=True))
    verbs = "\n".join(
        f"- `{name}` ({verb.kind}, {verb.group}{', long' if verb.long else ''}): {summary(name)}"
        for name, verb in VERBS.items()
        if name in run
    )
    served = ", ".join(f"`{name}`" for name in enabled() if name in SERVED)
    example = "(`job.status()`)"
    histories = (
        "`history/undo.json`: the undo steps; "
        "`sections/<name>/history.jsonl`: every registration a section held."
    )
    return f"""# LangSlice job folder

One registration job: the sections in `{images}` placed in a BrainGlobe atlas.
Written by LangSlice {langslice.__version__} from its code; regenerated on open, so do not edit it.

A registering agent's job is the message that launched it, made by
`langslice job {layout.folder} launch` (its `result.role` names the subagent).

## Files: settings, state and derived outputs
- `state.json`: THE TRUTH. Order, positions, flips, transforms and the applied
  deformation of every section. Change it through the verbs below; a direct
  edit by a script is picked up by a running agent as one undo step.
- `registration.json`: the same registrations in public units (read only,
  rewritten on every change): per section its parameters and `pixel_to_atlas_um`
  (image file pixel [row, col, 1] -> atlas um).
- `job.json`: settings (tasks, atlas, plane); {histories}
- `sections/<name>/`: per section `deformable/<key>/` (applied deformation
  records), `views/`, and the
  maps written by `export_maps` (on the image's working copy; submit does not write them):
  - `coords.tif`: float32 (3, rows, cols) atlas um per pixel, NaN outside the atlas.
  - `labels.tif`: uint32 atlas ids per pixel (0 outside the atlas); `labels_fiji.tif`
    + `labels.csv`: a uint16 index Fiji opens, and index -> id, acronym, name, RGB.
  - `residual.tif`: float32 (2, rows, cols) (drow, dcol) px of an applied deformation;
    `maps.json`: the grid, its pixel_to_atlas_um, the parameters they came from.
- `views/`, `views.jsonl` (pictures, their index); `exports/` (results, `quicknii.json`,
  `visualign.json`); `logs/` (events, background runs, CLI calls, each reply in `calls/`,
  each MCP tool's full answer in `replies/`).
Maps and pictures are derived, never read back: editing one changes no registration.

## Pictures and coordinates
Each picture folder holds `view.jpg` (what was shown), `view.json` (its frame) and, for a section
on its atlas, `labels.tif` (uint32 atlas ids per pixel) and `borders.png` (the drawn borders).
`job.pictures.saved(NUMBER).atlas_um()` in a script: every
pixel's atlas position, (rows, cols, 3) float32. Coordinates are BrainGlobe atlas micrometres in
the atlas's own axis order (its orientation string; packaged atlases are `asr`: 0 anterior to
posterior, 1 superior to inferior, 2 right to left), voxel i's centre at i * resolution. Pixels
are (row, col), centres at integers. Section positions in `state.json` and the verbs are
millimetres along the slicing axis.

## Command line (JSON on stdout: ok, result, artifacts, warnings, next)
For the session that sets a job up and checks it, not for registering:
`langslice job {layout.folder} COMMAND`: `init` (`schema init`: its flags), `launch`,
`status`, `review_comments` (the window's review comments),
`export_maps` (answers within 30 s: its result, or its run id; `wait [id]`, `runs`),
`env`, `python SCRIPT`.
Exit codes: 0 ok, 2 bad arguments, 3 refused by the job (`error.code`, `error.message`), 4 internal.

## Tools
A script has these as methods (Python, below, `help(job.TOOL)` for one's arguments); a
registration agent's MCP serves {served} and no other, so the rest are called from a script.
`langslice job {layout.folder} schema TOOL [TOOL ...]` gives each one's arguments as JSON
(every tool without one); `{TOOLS_FILE}`, where `init` or `launch` wrote it, holds the same.
{verbs}

## Python
`import langslice; job = langslice.open_job("{layout.folder}")`; the verbs are methods
with the tools' arguments and some only a script has {example}; `LIBRARY.md` lists every
class and function a script uses with its signature; `help(job)` lists every
one and the handle's own methods, `help(job.NAME)` one's arguments, `help(langslice)`
the rest of the library. Each returns, once its pictures are
on disk, a JSON-safe dict: the tool's reply in full (status rows with every field, null
where unset); `reply.pictures` holds its pictures, each with `.path` (the file to open),
`.number` (what `zoom` takes), `.caption` and `.image` (PIL).
A script's writes and a registration agent's tools share the folder's lock; a long fit
re-checks each section before it applies (`STALE_INPUT`: run it again for that section).
The job's atlas is `job.atlas` (planes at any depth and cutting angles, regions by name,
its volumes) and a section is `job.section("<file>")`; `help(job)` indexes both.
Keep your own files here, never in /tmp: scripts in `scripts/`, the rest in `scratch/`.
Run a script with the job's own Python, `env/` here (made by `launch`, whose message
names its interpreter, or by `langslice job {layout.folder} python
scripts/NAME.py [ARGS]`; `env install PACKAGE ...` adds packages).
Your own method reads through `job.atlas` and `job.section(...)`. Its result (an affine, a
warp field, a position) is a proposal the section makes (`.transform_from`, `.deformation_from`,
`.placed_at`): `proposal.picture()` draws it, `job.write([proposal])` writes it (`help(job)`).
"""


def write_card(layout: JobLayout) -> list[Path]:
    """Write the card into the job folder where it is missing or worded
    differently; return the files written. Never raises: a card that cannot
    be written is logged."""
    text = card_text(layout)
    written: list[Path] = []
    for name in CARD_FILES:
        path = layout.folder / name
        try:
            if path.exists() and path.read_text(encoding="utf-8") == text:
                continue
            path.write_text(text, encoding="utf-8", newline="\n")
            written.append(path)
        except OSError:
            logger.warning("Could not write the reference card %s", path, exc_info=True)
    return written
