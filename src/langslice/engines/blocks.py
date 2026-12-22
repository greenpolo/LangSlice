"""What the in-tree engines share on top of a section and its atlas plane (a caller's own fixed
and moving images are read by :mod:`langslice.job.given_images`): the section image as pixels on
the fixed image grid, the section's
deformation and placement in native pixels, the marked damage on the plane, and the ``inputs`` /
``estimated`` blocks every fit reply carries.

A section's fixed image is ``section.image(name)`` (the fixed image grid in the section's
millimetres), its placement ``section.transform(plane)`` (millimetres to atlas micrometres) and the
moving image ``job.atlas.reslice(plane, name)`` (the plane's native pixels in atlas micrometres);
the helpers here only read those in the pixels an engine works in. A reply names what the fit used
and nothing about how well it did.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane
from langslice.core.geometry.image import Image
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.channels import named
from langslice.job.given_images import fixed_on_grid, moving_on_plane
from langslice.job.section import Section

if TYPE_CHECKING:
    from langslice.job.atlas import Atlas

NISSL = "nissl"
MIXTURE_SAVED = "saved with the deformation"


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
    """A section image as a registration's fixed image reads it: grey 0..255 on the fixed image
    grid."""
    return np.asarray(section.image(name).array, np.float64)


def section_grey(section: Section, image: Any) -> np.ndarray:
    """The section image *image* (a name, or one of your own as ``register`` takes it) as one grey
    channel on the fixed image grid, float64; ``BAD_ARGUMENT`` for one of more than one channel."""
    if isinstance(image, str):
        return fixed_image(section, image)
    values = np.asarray(fixed_on_grid(image, section).array, dtype=np.float64)
    if values.ndim != 2:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"{section.id}: the section image is one grey channel on the fixed image grid; "
            f"got {values.shape}",
        )
    return values


def section_rgb(section: Section, image: Any) -> np.ndarray:
    """The section image *image* (:func:`section_grey`, 0..255 as ``section.image`` gives) as RGB
    ``uint8`` (three equal planes)."""
    if isinstance(image, str):
        grey = np.asarray(section.image(image).array).astype(np.uint8)
    else:
        grey = np.clip(section_grey(section, image), 0.0, 255.0).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=2)


def atlas_plane_image(section: Section, image: Any) -> Image:
    """The atlas image *image* (a name, a volume on the atlas grid or an ``Image`` in atlas
    micrometres, resampled) on the section's native plane pixels, float32."""
    held = moving_on_plane(image, section, section.slice_plane)
    return held.with_array(np.asarray(held.array, dtype=np.float32))


def atlas_name(section: Section, image: Any) -> str:
    """The atlas image *image* reads (:func:`resolved_name`), or the type of one of your own
    (``named``)."""
    return resolved_name(section, image) if isinstance(image, str) else str(named(image))


def applied_map(section: Section) -> np.ndarray | None:
    """The section's registration with its deformation as native pixels of every fixed image grid
    pixel (``section.native_xy()``); None while it holds no deformation."""
    if not section.deformation:
        return None
    return section.native_xy()


def moving_to_fixed(section: Section) -> np.ndarray:
    """3x3: native atlas pixels to fixed image grid pixels under the section's linear placement (the
    inverse of ``section.fixed_to_moving``)."""
    return np.linalg.inv(np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]]))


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


def point_pairs_refusal(section: Section, given: Any, third: str) -> RefusedError | None:
    """Why *given*, a script's own point pairs for *section* (``(section_xy, atlas_um)`` or with a
    *third* entry: ``(n, 2)`` image file pixels and ``(n, 3)`` atlas micrometres, one row per pair),
    cannot be read; None when it can, or when nothing is given."""
    if given is None:
        return None
    if not isinstance(given, (tuple, list)) or len(given) not in (2, 3):
        return RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"{section.id}: pairs are (section_xy, atlas_um) or (section_xy, atlas_um, {third}); "
            f"got a {type(given).__name__}",
        )
    section_xy = np.asarray(given[0], dtype=np.float64)
    atlas_um = np.asarray(given[1], dtype=np.float64)
    if section_xy.ndim != 2 or section_xy.shape[1] != 2 or atlas_um.shape != (len(section_xy), 3):
        return RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"{section.id}: section_xy is (n, 2) image file pixels and atlas_um (n, 3) atlas "
            f"micrometres, one row per pair; got {section_xy.shape} and {atlas_um.shape}",
        )
    if not len(section_xy) or not (np.isfinite(section_xy).all() and np.isfinite(atlas_um).all()):
        return RefusedError(
            RefusalCode.BAD_ARGUMENT, f"{section.id}: pairs are one or more finite rows"
        )
    return None


def extra_tuple(section_image: Any, given: Sequence[str] | None) -> tuple[str, ...]:
    """A fit's ``extra_images``, each once; ``BAD_ARGUMENT`` if one is the section image, or
    beside a section image of your own (stack your channels into it instead)."""
    names = tuple(dict.fromkeys(given or ()))
    if names and not isinstance(section_image, str):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "extra_images go beside a named section image; stack your own channels into "
            "section_image instead",
        )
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
    section_image: Any,
    atlas_image: Any,
    mask: str,
    brightness: str,
    extra_images: Sequence[str] = (),
) -> dict[str, Any]:
    """The ``inputs`` block of one section: the section image (name, kind, file, digest), the
    further images fitted with it, the atlas image (as asked and as resolved), the section mask
    (``"none"`` or ``"script"``), the atlas-side damage and what the engine does to brightness.
    """
    from langslice.core.atlas.images import nissl_note
    from langslice.job.masks import damage_margin_um

    by_name = isinstance(atlas_image, str)
    note = nissl_note(section.reach.run.workspace.atlas, atlas_image) if by_name else None
    return {
        "section_image": image_reference(section, section_image)
        if isinstance(section_image, str)
        else {"name": named(section_image)},
        **(
            {"extra_images": [image_reference(section, name) for name in extra_images]}
            if extra_images
            else {}
        ),
        "atlas_image": named(atlas_image),
        "atlas_image_resolved": atlas_name(section, atlas_image),
        **({"atlas_image_note": note} if note and atlas_image == NISSL else {}),
        "mask": mask,
        "damage": {
            "regions": list(section.damaged_regions),
            "margin_mm": damage_margin_um(section) / 1000.0,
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
    """The ``estimated`` block: the engine's own mixture weights (saved with the deformation) and
    the share of the tissue it left out; None when it estimated nothing.
    """
    if weights is None:
        return None
    return {"mixture": MIXTURE_SAVED, "left_out_fraction": left_out_fraction(weights, inside)}
