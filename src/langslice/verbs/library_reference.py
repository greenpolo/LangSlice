"""The worked examples the job folder's ``AGENTS.md`` ends with, and ``ENGINES.md``: what each
engine is for, what its paper and LangSlice's tests found."""

from __future__ import annotations

from pathlib import Path

ENGINES_FILE = "ENGINES.md"


OWN_FIT_EXAMPLE = """## Worked example: a registration in your own code

Each section's fixed image and the atlas read on the same grid through its
linear placement (`native_xy` gives the native atlas pixel `[x, y]` under each
fixed image pixel, `plane.sample` reads the atlas there), registered by an
optimiser of your own that returns that map, moved: `deformation_from` turns
it into a registration of the section, computes its inverse and unfolds it
(`transform_from` takes a 2x3 matrix instead).

```python
import langslice

job = langslice.open_job(r"{folder}")
registrations = []
for section in job.sections:
    fixed = section.image("preprocessed").array
    start = section.native_xy(warp="linear")
    moving = section.plane.sample("nissl", xy=start)
    native_xy = my_registration(fixed, moving, start)
    registrations.append(section.deformation_from(native_xy, unfold=True))
print(job.pictures.show(registrations[0].picture())[0].path)
job.write(registrations)
```
"""


PIECE_EXAMPLE = """## Worked example: a piece of tissue fitted on its own

A cerebellum cut free of the rest of a section, started at the atlas
cerebellum's centre and size, fitted to it alone and joined back to the
body's warp. The section, the tissue threshold (tissue bright; `<` on a white
slide), the split width and the regions are this example's: `job.atlas.tree`
gives this atlas's acronyms. Look at the picture before writing it with
`job.write([joined])`: the blended ground between pieces can fold, so compare
its overlay with one whole-section warp's.

```python
import numpy as np
from scipy import ndimage
from skimage import filters

import langslice

job = langslice.open_job(r"{folder}")
section = job.section("s017")
grey = section.image("preprocessed").array
tissue = ndimage.binary_fill_holes(grey > filters.threshold_otsu(grey))
body, loose = langslice.pieces(section, tissue, split_um=150)[:2]
regions = job.atlas.regions(["CB"])
plane = section.plane
target = plane.mask(regions).reshape(plane.grid_shape)


def centre_and_spread(mask):
    rows, cols = np.nonzero(mask)
    return np.array([cols.mean(), rows.mean()]), np.hypot(cols.std(), rows.std())


(piece_at, piece_spread), (atlas_at, atlas_spread) = map(centre_and_spread, (loose, target))
scale = atlas_spread / piece_spread
offset = atlas_at - scale * piece_at
start = section.transform_from(np.hstack([scale * np.eye(2), offset[:, None]]))
prepared = (langslice.ResampleToSpacing(), langslice.EdgeChannel())
fitted = langslice.register(
    [section],
    langslice.ElastixAffineRegistration(transform="similarity"),
    preprocess=prepared,
    fixed_mask=loose,
    moving_mask=langslice.dilate(target, 300, um_per_px=min(plane.px_um)),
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


def worked_examples(folder: str) -> str:
    """The worked examples for the job in *folder*, each a heading, its text and its script."""
    return "\n".join(
        example.replace("{folder}", folder) for example in (OWN_FIT_EXAMPLE, PIECE_EXAMPLE)
    )


def engines_text() -> str:
    """The text of ``ENGINES.md`` as the package ships it."""
    from importlib.resources import files

    return files("langslice.engines").joinpath(ENGINES_FILE).read_text(encoding="utf-8")


def write_engine_notes(folder: Path) -> Path | None:
    """Write ``ENGINES.md`` into *folder*; its path, or None when it could not be written."""
    import logging

    path = Path(folder) / ENGINES_FILE
    try:
        with path.open("w", encoding="utf-8", newline="\n") as output:
            output.write(engines_text())
    except Exception:
        logging.getLogger(__name__).warning("Could not write %s", path, exc_info=True)
        return None
    return path
