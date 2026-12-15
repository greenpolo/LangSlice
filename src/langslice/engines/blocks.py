"""What the in-tree engines share on top of a section and its atlas plane: the section image as
pixels on the fit grid, the map from fit-grid pixels to the plane's native pixels through a
transform, the marked damage on the plane, and the ``inputs`` / ``estimated`` blocks every fit
reply carries.

A section's fixed image is ``section.image(name)`` (the fit grid in the section's millimetres),
its placement ``section.transform(plane)`` (millimetres to atlas micrometres) and the moving
image ``job.atlas.reslice(plane, name)`` (the plane's native pixels in atlas micrometres); the
helpers here only read those in the pixels an engine works in. A reply names what the fit used
and nothing about how well it did.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.geometry.affine import IDENTITY_PARAMS
from langslice.core.geometry.image import Image, homogeneous
from langslice.core.geometry.transforms import Transform
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.section import Section, linear_frame

if TYPE_CHECKING:
    from langslice.job.atlas import Atlas

NISSL = "nissl"
SORTING_SAVED = "saved with the deformation"


def atlas_of(section: Section) -> Atlas:
    """The library atlas of *section*'s job."""
    from langslice.job.atlas import Atlas

    return Atlas(section.reach.run, section.reach.records)


def planes_of(section: Section, plane: SlicePlane | None = None) -> AtlasPlanes:
    """The atlas cut at *plane* (the section's own by default), as ``AtlasPlanes``."""
    run = section.reach.run
    return (section.slice_plane if plane is None else plane).on(
        run.workspace.atlas, run.state.plane
    )


def moving_image(section: Section, name: str, plane: SlicePlane | None = None) -> Image:
    """The atlas image *name* (or ``annotation``) at *plane* (the section's own by default) on the
    plane's native pixels, float32 for an image, ids for the annotation; ``BAD_ARGUMENT`` naming
    the atlas's images for one it lacks."""
    held = atlas_of(section).reslice(section.slice_plane if plane is None else plane, name)
    if name == "annotation":
        return held
    return held.with_array(np.asarray(held.array, dtype=np.float32))


def resolved_name(section: Section, asked: str) -> str:
    """The atlas image *asked* reads (``nissl`` resolves to the atlas's own)."""
    from langslice.core.atlas.images import resolve_image

    try:
        return resolve_image(section.reach.run.workspace.atlas, asked)
    except ValueError as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc


def fixed_image(section: Section, name: str) -> np.ndarray:
    """A section image as a registration's fixed image reads it: grey 0..255 on the fit grid."""
    return np.asarray(section.image(name).array, np.float64)


def section_rgb(section: Section, name: str) -> np.ndarray:
    """The section image *name* on the fit grid as RGB ``uint8`` (three equal planes)."""
    grey = np.asarray(section.image(name).array).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=2)


def native_map(
    section: Section, transform: Transform, plane: SlicePlane | None = None
) -> np.ndarray:
    """``(H, W, 2)``: the native pixel ``[x, y]`` of *plane* (the section's own by default) that
    *transform* (the section's millimetres to atlas micrometres) takes each fit-grid pixel centre
    to."""
    width, height = section.fit_size
    step = section.mm_per_px
    grid = Image.grid((height, width), np.diag([step, step, 1.0]))
    points = transform.transform_points(grid.index_to_physical(grid.index_grid()))
    planes = planes_of(section, plane)
    to_um = np.asarray(planes.pixel_to_um(), dtype=np.float64).reshape(3, 3)
    native = Image.grid(planes.grid_shape, homogeneous(to_um[:, :2], to_um[:, 2]))
    return native.physical_to_index(points)


def applied_map(section: Section) -> np.ndarray | None:
    """The section's registration with its deformation as :func:`native_map` gives it; None while
    it holds no deformation."""
    if not section.deformation:
        return None
    return native_map(section, section.transform(deformation=True))


def placed_matrix(section: Section) -> np.ndarray:
    """3x3: native atlas pixels to fit-grid pixels under the section's linear placement (the
    inverse of ``section.fit_to_native``)."""
    return np.linalg.inv(np.vstack([section.fit_to_native, [0.0, 0.0, 1.0]]))


def damage_margin_mm(section: Section) -> float:
    """The margin every native fit leaves around marked damage, mm at the atlas's brain size."""
    from langslice.core.atlas.brain_size import brain_scale
    from langslice.core.geometry.mask_margins import EXCLUSION_MARGIN_MM

    return round(float(EXCLUSION_MARGIN_MM * brain_scale(section.reach.run.workspace.atlas)), 4)


def damage(section: Section, labels: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """``(excluded, zone)`` on the section's native plane (*labels* its annotation there): the
    pixels of its marked damage regions (sides included) and those widened by
    :func:`damage_margin_mm`, which every native fit leaves out; ``(None, None)`` while none is
    marked."""
    from langslice.core.atlas.regions import RegionSet
    from langslice.core.sections.damage import exclusions
    from langslice.core.sections.mask_shapes import grown

    record = section.reach.records.get(section.id)
    _, marked = exclusions(record)
    if not marked:
        return None, None
    atlas = section.reach.run.workspace.atlas
    planes = planes_of(section)
    identity = linear_frame(section.reach, record, IDENTITY_PARAMS)
    to_fit = identity.placement.plane_to_pixels(identity.fit_mm_per_px)
    lost = RegionSet.of(atlas, marked)
    excluded = lost.mask(np.asarray(labels), lost.sides_on(planes, to_fit))
    spacing_mm = float(np.mean(planes.px_um)) / 1000.0
    return excluded, grown(excluded, damage_margin_mm(section) / spacing_mm) > 0


@dataclass(frozen=True)
class ChannelScale:
    """How a further section image (a cell density, a marker) is scaled beside the section image.

    The section image is scaled by its own slide and tissue levels; a further image may be sparse,
    so it is divided by its ``top_percentile`` inside the section's tissue outline instead, and an
    image whose percentile is under ``min_level`` (nothing there) is refused.
    """

    top_percentile: float = 99.0
    min_level: float = 1.0


CHANNEL_SCALE = ChannelScale()


def extra_tuple(section_image: str, given: Sequence[str] | None) -> tuple[str, ...]:
    """A fit's ``extra_images``, each once; ``BAD_ARGUMENT`` if one is the section image."""
    names = tuple(dict.fromkeys(given or ()))
    if section_image in names:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"{section_image!r} is the section image; extra_images names the others",
        )
    return names


def extra_channels(section: Section, names: Sequence[str], inside: np.ndarray) -> list[np.ndarray]:
    """The further section images *names*, each about 0 where empty and 1 at its top in *inside*."""
    planes: list[np.ndarray] = []
    for name in names:
        plane = fixed_image(section, name)
        values = np.asarray(plane, np.float32)
        held = values[np.asarray(inside, bool)] if np.any(inside) else values.ravel()
        top = float(np.percentile(held, CHANNEL_SCALE.top_percentile))
        if top < CHANNEL_SCALE.min_level:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"the section image {name!r} holds nothing inside the section's tissue",
            )
        planes.append(values / top)
    return planes


def image_reference(section: Section, name: str) -> dict[str, Any]:
    """What names the section image *name* in a reply (``{name, kind, file, digest}``);
    ``NOT_FOUND`` for one the section lacks."""
    from langslice.core.sections.images import read_image

    known = section.image_names
    if name not in known:
        raise RefusedError(
            RefusalCode.NOT_FOUND,
            f"{section.id} has no section image {name!r}; its images: {', '.join(known)}",
            images=list(known),
        )
    reach = section.reach
    return read_image(reach.run.workspace, reach.records.get(section.id), name).payload()


def inputs_block(
    section: Section,
    *,
    section_image: str,
    atlas_image: str,
    mask: str,
    brightness: str,
    extra_images: Sequence[str] = (),
) -> dict[str, Any]:
    """The ``inputs`` block of one section: the section image (name, kind, file, digest), the
    further images fitted with it, the atlas image (as asked and as resolved), the section mask
    (``"none"`` or ``"script"``), the atlas-side damage and what the engine does to brightness.
    """
    from langslice.core.atlas.images import nissl_note

    note = nissl_note(section.reach.run.workspace.atlas, atlas_image)
    return {
        "section_image": image_reference(section, section_image),
        **(
            {"extra_images": [image_reference(section, name) for name in extra_images]}
            if extra_images
            else {}
        ),
        "atlas_image": atlas_image,
        "atlas_image_resolved": resolved_name(section, atlas_image),
        **({"atlas_image_note": note} if atlas_image == NISSL and note else {}),
        "mask": mask,
        "damage": {
            "regions": list(section.damaged_regions),
            "margin_mm": damage_margin_mm(section),
            "side": "atlas",
        },
        "brightness": brightness,
    }


def left_out_fraction(weights: np.ndarray, inside: np.ndarray) -> float | None:
    """The share of the tissue (*inside*) whose weight is under one half."""
    inside = np.asarray(inside, bool)
    if not inside.any():
        return None
    return round(float((np.asarray(weights, np.float32) < 0.5)[inside].mean()), 3)


def estimated_block(weights: np.ndarray | None, inside: np.ndarray) -> dict[str, Any] | None:
    """The ``estimated`` block: the engine's own sorting (saved with the deformation) and the
    share of the tissue it left out; None when it estimated nothing.
    """
    if weights is None:
        return None
    return {"sorting": SORTING_SAVED, "left_out_fraction": left_out_fraction(weights, inside)}
