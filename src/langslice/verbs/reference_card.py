"""The job folder's reference card (``AGENTS.md``, and ``CLAUDE.md`` importing it) with its
worked examples, and ``ENGINES.md``."""

from __future__ import annotations

import logging
from importlib.resources import files
from pathlib import Path

import langslice
from langslice.job.folder.layout import JobLayout
from langslice.verbs.events import MCP_TOOLS

logger = logging.getLogger(__name__)

CARD_FILES = ("AGENTS.md", "CLAUDE.md")
CLAUDE_IMPORT = "@AGENTS.md\n"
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
fitted = langslice.register(
    [section],
    langslice.ElastixAffineRegistration(transform="similarity"),
    fixed_mask=loose,
    moving_mask=langslice.dilate(target, 300, um_per_px=min(plane.px_um)),
    initial_transform=start,
)
warped = langslice.register([section], langslice.FireantsSyNRegistration(), fixed_mask=body)
joined = section.pieces_deformation(
    [(body, warped[0].map), (loose, fitted[0].matrix)],
    note="the cerebellum fitted on its own",
)
print(job.pictures.show(joined.picture())[0].path)
```
"""


TERMS_EXAMPLE = """## Worked example: a warp pulled to the tissue's outline, with landmarks

`langslice.FitTerms` adds the same terms to the Elastix B-spline and FireANTs'
SyN, from a tissue mask you make (LangSlice makes none):
- `edge_pull=3.0` adds the tissue mask against the atlas's brain (`atlas_mask`
  to drop nerves or the spinal cord) as a mean-squares channel at weight 3
  beside the image metric's 1, so the tissue's edge is pulled onto the atlas
  outline from as far as `edge_sigma_um` blurs it.
- `ignore_atlas_beyond_um=300.0` leaves out everything further than 300 um
  from the tissue at the start, on both sides: where tissue was lost, its
  atlas no longer pulls the edge out over the hole.
- `landmarks` rows are a fixed image grid pixel `[x, y]`, the native atlas
  pixel `[x, y]` it belongs at (a look picture's `frame.to_native` gives
  them; here two points moved a few pixels from the linear placement), and a
  weight.
- `lost_atlas_falloff_um=150.0` weighs the atlas where there is no tissue by a
  Gaussian of its distance to the tissue, and draws the outline the edge is
  pulled to in with it, so lost tissue's atlas nearer than the cutoff pulls
  less the further it lies.
- FireANTs' `loss=` is a loss of your own, added to the fit's on the images'
  channels warped to SyN's midpoint (`(1, C, H, W)` tensors and the compared
  pixels); `landmark_radius_um` is how much tissue around each landmark is
  pulled over with it.
- Over a stack, `terms` takes a list, one `FitTerms` per section in order:
  the sections fit together in one call, as fast as a call without terms,
  where a call per section fits them one at a time.

```python
import numpy as np
from scipy import ndimage

import langslice

job = langslice.open_job(r"{folder}")
section = job.section("s030")
grey = section.image("preprocessed").array.astype(np.float32)
tissue = ndimage.binary_opening(grey > np.percentile(grey, 1) + 9, iterations=3)
fixed_xy = np.array([[120.0, 80.0], [150.0, 140.0]])
at = fixed_xy.astype(int)
native_xy = section.native_xy(warp="linear")[at[:, 1], at[:, 0]] + [[6.0, -4.0], [0.0, 5.0]]
terms = langslice.FitTerms(
    tissue_mask=tissue,
    edge_pull=3.0,
    ignore_atlas_beyond_um=300.0,
    lost_atlas_falloff_um=150.0,
    landmarks=np.hstack([fixed_xy, native_xy, [[3.0], [3.0]]]),
)
bspline = langslice.register(
    [section], langslice.ElastixBSplineRegistration(bending_weight=0.2), terms=terms
)


def outline_overlap(moved, fixed, mask):
    return -(moved[:, -1:] * fixed[:, -1:] * mask).mean()


syn = langslice.register(
    [section],
    langslice.FireantsSyNRegistration(correlation_radius_um=300.0, loss=outline_overlap),
    metric="local_correlation",
    terms=terms,
)
for fitted in (bspline, syn):
    print(job.pictures.show(fitted[0].picture())[0].path)


def tissue_of(each):
    grey = each.image("preprocessed").array.astype(np.float32)
    return ndimage.binary_opening(grey > np.percentile(grey, 1) + 9, iterations=3)


stack = langslice.register(
    job.sections,
    langslice.FireantsSyNRegistration(),
    terms=[langslice.FitTerms(tissue_mask=tissue_of(each), edge_pull=1.0) for each in job.sections],
)
```
"""


SPLIT_EXAMPLE = """## Worked example: tissue split into pieces that moved apart

A section cut into pieces that drifted apart on the slide: each piece is
registered with an Elastix affine on its own, that piece as the fixed mask and
as the tissue whose outline is pulled onto the atlas's, the pieces are joined
by `pieces_deformation`, and a B-spline over the whole tissue starts from the
joined pieces before anything is written. The section, the tissue threshold
(tissue darker than a white slide; `>` for bright tissue on black), the
smallest piece and the split width are this example's; a piece Elastix
refuses (too small to sample) is left out and said. Look at both pictures
before writing one with `job.write`.

```python
import numpy as np
from scipy import ndimage

import langslice

job = langslice.open_job(r"{folder}")
section = job.section("s050")
grey = ndimage.gaussian_filter(section.image("preprocessed").array.astype(np.float32), 2)
tissue = ndimage.binary_opening(grey < np.percentile(grey, 99) - 9, iterations=3)
moves = []
for piece in langslice.pieces(section, tissue, min_area_mm2=0.2, split_um=100):
    fitted = langslice.register(
        [section],
        langslice.ElastixAffineRegistration(),
        fixed_mask=piece,
        terms=langslice.FitTerms(tissue_mask=piece, edge_pull=3.0, ignore_atlas_beyond_um=300.0),
    )
    if not fitted:
        print("piece left out:", fitted.failed[0].refusal)
        continue
    moves.append((piece, fitted[0].matrix))
joined = section.pieces_deformation(moves, note="each piece's own affine")
warped = langslice.register(
    [section],
    langslice.ElastixBSplineRegistration(bending_weight=0.2),
    initial_transform=joined,
    terms=langslice.FitTerms(tissue_mask=tissue, edge_pull=3.0, ignore_atlas_beyond_um=300.0),
)
for made in (joined, warped[0]):
    print(job.pictures.show(made.picture())[0].path)
```
"""


def card_text(layout: JobLayout) -> str:
    images = str(layout.image_folder) if layout.image_folder is not None else "the images"
    served = ", ".join(f"`{name}`" for name in MCP_TOOLS)
    examples = "\n".join(
        example.replace("{folder}", str(layout.folder))
        for example in (OWN_FIT_EXAMPLE, PIECE_EXAMPLE, TERMS_EXAMPLE, SPLIT_EXAMPLE)
    )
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
- `views/`, `views.jsonl` (pictures, their index).
Pictures are derived, never read back: editing one changes no registration.

## Pictures and coordinates
Each picture folder holds `view.jpg` (what was shown) and `view.json` (what drew it, with its
frames). Coordinates are BrainGlobe atlas micrometres in
the atlas's own axis order (its orientation string; packaged atlases are `asr`: 0 anterior to
posterior, 1 superior to inferior, 2 right to left), voxel i's centre at i * resolution. Pixels
are (row, col) in arrays and in `registration.json`, centres at integers; the library's points
(`transform_points`, `landmark_warp`) are [x, y], x the column. Section positions in
`section.json` and the verbs are millimetres along the slicing axis.

The MCP serves {served}; every tool is also a method of `job` in a script
(`help(job.TOOL)` for one's arguments). A method returns a typed reply (its `pictures` saved, each
with its `path`) and a refused call raises `langslice.RefusedError`: a script checks no status.

`langslice.examples` holds sheets past agents built for every brain (all sections in stack
order, a section beside atlas planes at chosen depths, candidate fits side by side):
`python -m langslice.examples.contact_sheet --help`, likewise `depth_sheet` and
`candidate_sheet`; copy one into `scripts/` to change it.

{examples}"""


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


def engines_text() -> str:
    """The text of ``ENGINES.md`` as the package ships it."""
    return files("langslice.engines").joinpath(ENGINES_FILE).read_text(encoding="utf-8")


def write_engine_notes(folder: Path) -> Path | None:
    """Write ``ENGINES.md`` into *folder*; its path, or None when it could not be written."""
    path = Path(folder) / ENGINES_FILE
    try:
        path.write_text(engines_text(), encoding="utf-8", newline="\n")
    except OSError:
        logger.warning("Could not write %s", path, exc_info=True)
        return None
    return path
