"""The job folder's reference card: ``AGENTS.md``, and ``CLAUDE.md`` importing it."""

from __future__ import annotations

import logging
from pathlib import Path

import langslice
from langslice.job.folder.layout import JobLayout
from langslice.verbs.library_reference import worked_examples
from langslice.verbs.tools import SERVED

logger = logging.getLogger(__name__)

CARD_FILES = ("AGENTS.md", "CLAUDE.md")
CLAUDE_IMPORT = "@AGENTS.md\n"


def card_text(layout: JobLayout) -> str:
    images = str(layout.image_folder) if layout.image_folder is not None else "the images"
    served = ", ".join(f"`{name}`" for name in ("start_job", "show_stack", *SERVED))
    return f"""# LangSlice job folder

One registration job: the sections in `{images}` placed in a BrainGlobe atlas.
Written by LangSlice {langslice.__version__} from its code; regenerated on open, so do not edit it.
`help(langslice)` and `help(job)` describe the library; this card says where the job's files are
and ends with worked examples of scripts.

## Files: settings, state and derived outputs
- `stack.json` and `sections/<name>/section.json`: the checkpoint. The stack's settings and
  sections, then per section its order, position, angles, flip, affine, damage and applied
  deformation, written by `job.write` and the tools.
- `registration.json`: the same registrations in public units (read only, written at
  submit and by `export_maps`): per section its parameters and
  `pixel_to_atlas_um` (image file pixel [row, col, 1] -> atlas um).
- `job.json`: settings (tasks, atlas, plane).
- `sections/<name>/`: per section `section.json`, `deformable/<key>/` (the applied
  deformation's record; a replaced one is deleted) and `views/`.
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
(`transform_points`, landmarks) are [x, y], x the column. Section positions in
`section.json` and the verbs are millimetres along the slicing axis.

The MCP serves {served}; every tool is also a method of `job` in a script
(`help(job.TOOL)` for one's arguments).

`langslice.examples` holds sheets past agents built for every brain (all sections in stack
order, a section beside atlas planes at chosen depths, candidate fits side by side):
`python -m langslice.examples.contact_sheet --help`, likewise `depth_sheet` and
`candidate_sheet`; copy one into `scripts/` to change it.

{worked_examples(str(layout.folder))}"""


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
