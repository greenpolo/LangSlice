"""The job folder's reference card: ``AGENTS.md``, and ``CLAUDE.md`` importing it."""

from __future__ import annotations

import logging
from pathlib import Path

import langslice
from langslice.job.folder.layout import JobLayout
from langslice.verbs.descriptions.render import summary
from langslice.verbs.library_reference import VERBS, one_line
from langslice.verbs.served import SERVED

logger = logging.getLogger(__name__)

CARD_FILES = ("AGENTS.md", "CLAUDE.md")
CLAUDE_IMPORT = "@AGENTS.md\n"


def card_text(layout: JobLayout) -> str:
    images = str(layout.image_folder) if layout.image_folder is not None else "the images"
    served = ", ".join(f"`{name}`" for name in ("start_job", "show_stack", *SERVED))
    verbs = "\n".join(f"- `{name}`: {one_line(summary(name), 110)}" for name in VERBS)
    script_only = [f"`{name}`" for name in VERBS if name not in SERVED]
    in_scripts = f"{', '.join(script_only[:-1])} and {script_only[-1]}"
    return f"""# LangSlice job folder

One registration job: the sections in `{images}` placed in a BrainGlobe atlas.
Written by LangSlice {langslice.__version__} from its code; regenerated on open, so do not edit it.

## Files: settings, state and derived outputs
- `state.json`: THE TRUTH. Order, positions, flips, transforms and the applied
  deformation of every section. Change it through `job.write` and the verbs below; a
  running agent picks up a script's writes.
- `registration.json`: the same registrations in public units (read only, written at
  submit and by `export_maps`): per section its parameters and
  `pixel_to_atlas_um` (image file pixel [row, col, 1] -> atlas um).
- `job.json`: settings (tasks, atlas, plane).
- `sections/<name>/`: per section `deformable/<key>/` (the applied deformation's record; a
  replaced one is deleted) and `views/`.
- `views/`, `views.jsonl` (pictures, their index); `logs/replies/` (each MCP tool's full answer).
Pictures are derived, never read back: editing one changes no registration.

## Pictures and coordinates
Each picture folder holds `view.jpg` (what was shown), `view.json` (its frame) and, for a section
on its atlas, `labels.tif` (uint32 atlas ids per pixel) and `borders.png` (the drawn borders).
`job.pictures.saved(NUMBER).atlas_um()` in a script: every
pixel's atlas position, (rows, cols, 3) float32. Coordinates are BrainGlobe atlas micrometres in
the atlas's own axis order (its orientation string; packaged atlases are `asr`: 0 anterior to
posterior, 1 superior to inferior, 2 right to left), voxel i's centre at i * resolution. Pixels
are (row, col) in arrays and in `registration.json`, centres at integers; the library's points
(`transform_points`, landmarks, `to_atlas_um`) are [x, y], x the column. Section positions in
`state.json` and the verbs are millimetres along the slicing axis.

## Tools
The MCP serves {served} and no other. Every verb below is also a method of `job` in a script
(`help(job.TOOL)` for one's arguments); {in_scripts} are called from a script only.
{verbs}

## Python
`import langslice; job = langslice.open_job(r"{layout.folder}")`; the verbs are methods
with the tools' arguments. `LIBRARY.md` lists the names a script uses, one line each, and
`ENGINES.md` what each engine is for;
`help(job)` lists the job's, `help(job.NAME)` one's arguments, `help(langslice)` the rest
of the library. Each returns, once its pictures are
on disk, a JSON-safe dict: the tool's reply in full (status rows with every field, null
where unset); `reply.pictures` holds its pictures, each with `.path` (the file to open),
`.number` (what `zoom` takes), `.caption` and `.image` (PIL).
A script's writes and a registration agent's tools share the folder's lock; a long fit
re-checks each section before it applies (`STALE_INPUT`: run it again for that section).
The job's atlas is `job.atlas` (planes at any depth and cutting angles, regions by name,
its volumes) and a section is `job.section("<file>")`; `LIBRARY.md` lists both's members.
Keep your own files here, never in /tmp: scripts in `scripts/`, the rest in `scratch/`.
`langslice.examples` holds sheets past agents built for every brain (all sections in stack
order, a section beside atlas planes at chosen depths, candidate fits side by side):
`python -m langslice.examples.contact_sheet --help`, likewise `depth_sheet` and
`candidate_sheet`; copy one into `scripts/` to change it.
Run a script with the job's own Python, `env/` here; `langslice job {layout.folder} env install
PACKAGE` adds packages.
Your own method reads through `job.atlas` and `job.section(...)`. Its result (an affine, a
displacement field, a position) is a registration the section makes (`.transform_from`,
`.deformation_from`, `.placed_at`): `r.picture()` draws it, `job.write([r])` writes it, and a
registration you do not write is dropped (`help(job)`).
"""


def write_card(layout: JobLayout) -> list[Path]:
    """Write the card where it is missing or worded differently; return the files written (never
    raises).
    """
    texts = dict(zip(CARD_FILES, (card_text(layout), CLAUDE_IMPORT), strict=True))
    written: list[Path] = []
    for name, text in texts.items():
        path = layout.folder / name
        try:
            if path.exists() and path.read_text(encoding="utf-8") == text:
                continue
            path.write_text(text, encoding="utf-8", newline="\n")
            written.append(path)
        except OSError:
            logger.warning("Could not write the reference card %s", path, exc_info=True)
    return written
