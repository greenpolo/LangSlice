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
LINE_CHARS = 78

_ROLE = re.compile(r":\w+:`(?:~[^`]*\.)?~?([^`]*?)`")
_SENTENCE_END = re.compile(r"(?<=\.)\s")

VERBS = (
    "look",
    "zoom",
    "status",
    "machine",
    "review_comments",
    "make_image",
    "mark_damage",
    "set_landmarks",
    "landmark_triangulation",
    "submit",
    "export_maps",
)
JOB = ("atlas", "sections", "section", "pictures", "write", "writing", "folder", "context")
SECTION = (
    "name",
    "channels",
    "image_names",
    "image",
    "raster",
    "spacing_mm",
    "fixed_to_moving",
    "slice_plane",
    "plane_of",
    "native_xy",
    "to_atlas_um",
    "from_atlas_um",
    "region_at",
    "transform_points",
    "coverage",
    "fixed_space",
    "overlay",
    "initial_transform",
    "transform",
    "adjusted",
    "placed_at",
    "transform_from",
    "deformation_from",
    "pieces_deformation",
    "registration_from",
)
ATLAS = (
    "name",
    "orientation",
    "slicing",
    "images",
    "tree",
    "find",
    "regions",
    "acronyms",
    "partition",
    "planes",
    "extents",
    "placement_of",
    "reslice",
    "volume",
    "add_image",
    "region_means",
    "sampler",
)
PICTURES = (
    "show",
    "saved",
    "zoom",
    "sheet",
    "caption",
    "labelled",
    "masks",
    "planes",
)
REGISTRATION = (
    "at",
    "picture",
    "matrix",
    "deformation",
    "map",
    "note",
    "summary",
    "save",
)
REGISTRATIONS = ("save", "load")
SECTION_MASK = (
    "from_array",
    "pieces",
    "from_regions",
    "from_polygon",
    "from_brush",
    "full",
    "empty",
    "dilate",
    "erode",
    "seen_background",
    "on",
)
ATLAS_MASK = (
    "damage",
    "from_regions",
    "from_polygon",
    "from_brush",
    "from_array",
    "full",
    "empty",
    "dilate",
    "erode",
    "on",
)
ENGINES = (
    "register",
    "ElastixAffineRegistration",
    "ElastixBSplineRegistration",
    "FireantsAffineRegistration",
    "FireantsSyNRegistration",
    "LDDMMRegistration",
    "StainPreprocessing",
    "RegistrationResult",
    "stalign",
    "stalign_plane",
    "stalign_3d",
    "emlddmm",
    "emlddmm_plane",
    "spomialign",
    "spomialign_matches",
    "deepslice",
    "planes_near",
    "matched_fraction",
)
STACKFIT = (
    "StackImages",
    "StackPlacement",
    "losses",
    "search_depths",
    "fit_at_planes",
    "search_angles",
    "refine_stack",
    "SearchSettings",
    "DepthSearch",
    "AngleSearch",
    "CandidateFits",
)
FIXED_SPACE = ("shape", "spacing_mm", "origin_mm", "mask", "transformed_points", "registration")
IMAGE = ("size", "spacing", "values_at", "with_array")
TRANSFORMS = ("AffineTransform", "DisplacementField", "CompositeTransform", "resample")


def one_line(thing: Any, limit: int = LINE_CHARS) -> str:
    """The first sentence of *thing*'s help (or of the text *thing*), without reST markup, cut to
    *limit* characters."""
    doc = thing if isinstance(thing, str) else inspect.getdoc(thing) or ""
    text = _ROLE.sub(r"\1", " ".join(doc.split("\n\n", 1)[0].split()).replace("``", "`"))
    sentence = _SENTENCE_END.split(text, 1)[0].rstrip(".:")
    if len(sentence) <= limit:
        return sentence
    return sentence[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:( ") + "..."


def entry(owner: Any, name: str) -> str:
    """One cheat-sheet line: *name* of *owner*, with ``(...)`` when it is called."""
    member = inspect.getattr_static(owner, name, None)
    if member is None:
        member = getattr(owner, name)
    if isinstance(member, property):
        return f"- `{name}`: {one_line(member)}"
    if isinstance(member, staticmethod | classmethod):
        member = member.__func__
    called = inspect.isfunction(member) or inspect.ismethod(member)
    return f"- `{name}{'(...)' if called else ''}`: {one_line(member)}"


def group(title: str, owner: Any, names: Iterable[str]) -> list[str]:
    return [f"## {title}", "", *(entry(owner, name) for name in names), ""]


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


STACK_FIT_EXAMPLE = """## Worked example: a whole stack fitted in your own code

Every section's position, the stack's cutting angles and every in-plane
affine moved together by an optimiser of your own, against an atlas image
painted with each region's mean stain where the sections lie now. A white
slide's tissue is dark in its image and bright in `images.stain`, so its
means are turned over; on a dark-field section leave them as they are. The
loss, its weights and the steps are this example's.

```python
import torch
import langslice
from langslice.engines import stackfit
from langslice.engines.stackfit import losses

job = langslice.open_job(r"{folder}")
sections = sorted(job.sections, key=lambda section: section.position_mm)
means, _counts = job.atlas.region_means(sections)
job.atlas.add_image("painted", regions={region: 1.0 - mean for region, mean in means.items()})
sampler = job.atlas.sampler(images=("painted",))
images = stackfit.StackImages.read(sections, um_per_px=50.0, device=sampler.device)
model = stackfit.StackPlacement(sections, device=sampler.device)
optimiser = torch.optim.Adam([
    {"params": [model.start_mm, model.spacing_mm, model.offset_mm, model.angles_deg], "lr": 0.01},
    {"params": [model.matrix], "lr": 0.002},
    {"params": [model.shift], "lr": 0.5},
])
compared = images.tissue * images.valid
for step in range(200):
    optimiser.zero_grad()
    atlas = sampler(model.points(images.fit_xy))["painted"][:, None]
    loss = (1.0 - losses.correlation(images.stain, atlas, compared)).sum()
    loss = loss + model.drift().sum() + 10.0 * model.offset_mm.square().sum()
    loss.backward()
    optimiser.step()
registrations = model.registrations()
print(job.pictures.show(registrations[-1].picture())[0].path)
job.write(registrations, angles=model.angles)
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
prepared = (langslice.StainPreprocessing(),)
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
    from langslice.engines import stackfit
    from langslice.job.atlas import Atlas
    from langslice.job.fixed_space import FixedSpace
    from langslice.job.masks import AtlasMask, SectionMask
    from langslice.job.pictures import Pictures
    from langslice.job.registration import Registration, Registrations
    from langslice.job.section import Section
    from langslice.verbs.descriptions.render import summary
    from langslice.verbs.handle import JobHandle

    verbs = [f"- `{name}(...)`: {one_line(summary(name))}" for name in VERBS]
    lines = [
        "# LangSlice library",
        "",
        f'`import langslice; job = langslice.open_job(r"{folder}")`. What each public name is '
        "for, one line each; `help(name)` gives the arguments and the rest.",
        "",
        "## Verbs: methods of `job` (`job.look(...)`), with the tools' arguments",
        "",
        *verbs,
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
        *group("langslice.engines.stackfit (searches over a whole stack)", stackfit, STACKFIT),
        *group(
            "langslice.Image (pixels and `affine`; use it as an array: `image < 5`, `image[y, x]`)",
            Image,
            IMAGE,
        ),
        *group("Transforms (RegistrationResult.transform)", transforms, TRANSFORMS),
        "Other names (loss terms, preparation steps, settings): `help(langslice.engines)`, "
        "`help(langslice.engines.stackfit)`.",
        "",
    ]
    lines.append(OWN_FIT_EXAMPLE.replace("{folder}", folder))
    lines.append(STACK_FIT_EXAMPLE.replace("{folder}", folder))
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
