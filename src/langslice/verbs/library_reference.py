"""``LIBRARY.md`` in a job folder: a cheat sheet of the names a script uses, one line each; and
``ENGINES.md`` beside it: what each engine is for, what its paper and LangSlice's tests found."""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

LIBRARY_FILE = "LIBRARY.md"
ENGINES_FILE = "ENGINES.md"


OWN_FIT_EXAMPLE = """## Worked example: a registration in your own code

Every section's fixed image space at 256 pixels, the atlas resampled into it,
registered together by an optimiser of your own: `A` holds each section's
affine (2x3) and `u` its displacement field (256, 256, 2), both in pixels of
the space, the moving image sampled at `A @ (x, y, 1) + u` (torch's
`grid_sample` with `affine_grid` plus a displacement field). LangSlice
composes the result with the section's placement, computes its inverse and
unfolds it.

```python
import numpy as np
import langslice

job = langslice.open_job(r"{folder}")
spaces = [section.fixed_space(size=256, square=True) for section in job.sections]
fixed = np.stack([space.fixed["preprocessed"] for space in spaces])
moving = np.stack([space.moving["nissl"] for space in spaces])
A, u = my_registration(fixed, moving)
registrations = [
    space.registration(affine=a, displacement_field=f, unfold=True)
    for space, a, f in zip(spaces, A, u)
]
print(job.pictures.show(registrations[0].picture())[0].path)
job.write(registrations)
```
"""


PIECE_EXAMPLE = """## Worked example: a piece of tissue fitted on its own

A cerebellum cut free of the rest of a section, fitted to the atlas
cerebellum alone and joined back to the body's warp. The section, the tissue
threshold (tissue bright; `<` on a white slide), the split width and the
regions are this example's: `job.atlas.tree` gives this atlas's
acronyms. Look at the picture before writing it with `job.write([joined])`:
the blended ground between pieces can fold, so compare its overlay with one
whole-section warp's.

```python
from scipy import ndimage
from skimage import filters

import langslice
from langslice import AtlasMask, SectionMask

job = langslice.open_job(r"{folder}")
section = job.section("s017")
grey = section.image("preprocessed").array
tissue = ndimage.binary_fill_holes(grey > filters.threshold_otsu(grey))
body, loose = SectionMask.pieces(section, tissue, split_um=150)[:2]
regions = job.atlas.regions(["CB"])
start = section.initial_transform(regions, tissue=loose)
prepared = (langslice.ResampleToSpacing(), langslice.EdgeChannel())
fitted = langslice.register(
    [section],
    langslice.ElastixAffineRegistration(transform="similarity"),
    preprocess=prepared,
    fixed_mask=loose,
    moving_mask=AtlasMask.from_regions(regions).dilate(300),
    initial_transform=start,
)
warped = langslice.register(
    [section], langslice.FireantsSyNRegistration(), preprocess=prepared, fixed_mask=body
)
joined = section.pieces_deformation(
    [(body, warped[0].map), (loose, fitted[0].matrix)],
    note="the cerebellum fitted on its own",
)
print(job.pictures.show(joined.picture())[0].path)
```
"""


def library_text(folder: str) -> str:
    from langslice import engines
    from langslice.core.geometry import transforms
    from langslice.core.geometry.image import Image
    from langslice.job.atlas import Atlas
    from langslice.job.fixed_space import FixedSpace
    from langslice.job.masks import AtlasMask, SectionMask
    from langslice.job.pictures import Pictures
    from langslice.job.registration import Registration, Registrations
    from langslice.job.section import Section
    from langslice.verbs.handle import JobHandle

    lines = [
        "# LangSlice library",
        "",
        f'`import langslice; job = langslice.open_job(r"{folder}")`. What each public name is '
        "for, one line each; `help(name)` gives one name's arguments and the rest. The verbs "
        "are methods of `job`, listed in `AGENTS.md` beside this file.",
        "",
        *group("job", JobHandle, JOB),
        *group("job.section(name), job.sections", Section, SECTION),
        *group("job.atlas", Atlas, ATLAS),
        *group("job.pictures", Pictures, PICTURES),
        *group(
            "langslice.Registration (a section's result, not written: `transform`, "
            "`position_mm`, `at_position_mm`, `at_angles`; job.write([r]) writes it)",
            Registration,
            REGISTRATION,
        ),
        *group(
            "langslice.Registrations (what the engines return: a list of them, the candidates "
            "that failed in `.failed`)",
            Registrations,
            REGISTRATIONS,
        ),
        *group(
            "section.fixed_space(...): `fixed`, `moving` (dicts of arrays) and `labels`",
            FixedSpace,
            FIXED_SPACE,
        ),
        *group(
            "langslice.SectionMask (on the fixed image grid; reads as a bool array, "
            "and a bool or 0..1 array does wherever a mask does; LangSlice makes no "
            "tissue mask: make one from `section.image(name).array` with numpy, scipy "
            "or scikit-image)",
            SectionMask,
            SECTION_MASK,
        ),
        *group("langslice.AtlasMask (a mask on the atlas plane)", AtlasMask, ATLAS_MASK),
        *group("langslice.engines", engines, ENGINES),
        *group(
            "langslice.Image (pixels and `affine`; use it as an array: `image < 5`, `image[y, x]`)",
            Image,
            IMAGE,
        ),
        *group("Transforms (RegistrationResult.transform)", transforms, TRANSFORMS),
        "The single preparation steps are in `langslice.engines.stain`.",
        "",
    ]
    lines.append(OWN_FIT_EXAMPLE.replace("{folder}", folder))
    lines.append(PIECE_EXAMPLE.replace("{folder}", folder))
    return "\n".join(lines).rstrip() + "\n"


def engines_text() -> str:
    """The text of ``ENGINES.md`` as the package ships it."""
    from importlib.resources import files

    return files("langslice.engines").joinpath(ENGINES_FILE).read_text(encoding="utf-8")


def write_library(folder: Path) -> Path | None:
    """Write ``LIBRARY.md`` and ``ENGINES.md`` into *folder*; LIBRARY.md's path, or None when
    they could not be written."""
    import logging

    path = Path(folder) / LIBRARY_FILE
    try:
        with path.open("w", encoding="utf-8", newline="\n") as output:
            output.write(library_text(str(folder)))
        with (Path(folder) / ENGINES_FILE).open("w", encoding="utf-8", newline="\n") as output:
            output.write(engines_text())
    except Exception:
        logging.getLogger(__name__).warning("Could not write %s", path, exc_info=True)
        return None
    return path
