"""The atlas's own images: its template and every additional reference it ships."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
from scipy import ndimage

from langslice.core.atlas.disk_cache import Allocate, built_volume, cached_volume, slabs
from langslice.core.space import atlas_space_context

TEMPLATE = "template"
NISSL = "nissl"

BORROWED_NISSL = "ccfv3augmented_nissl"
AUGMENTED_ATLAS = "ccfv3augmented_mouse_25um"
AUGMENTED_VOXEL_MM = 0.025
AUGMENTED_AP_OFFSET_MM = 0.35
_CCFV3_EXTENT_MM = (13.2, 8.0, 11.4)
CCFV3_SPACES = frozenset({"allen-adult-mouse-ccf-space", "allen_mouse-space"})
_borrowed: dict[tuple[str, tuple[int, ...]], np.ndarray] = {}


def _coordinate_space(atlas: Any) -> str | None:
    """The coordinate space the atlas's BrainGlobe metadata names, if any."""
    metadata = getattr(atlas, "metadata", None)
    space = metadata.get("coordinate_space") if isinstance(metadata, dict) else None
    return str(space.get("name")) if isinstance(space, dict) and space.get("name") else None


def _takes_borrowed_nissl(atlas: Any) -> bool:
    try:
        context = atlas_space_context(atlas)
    except (AttributeError, LookupError, TypeError, ValueError):
        return False
    space = _coordinate_space(atlas)
    if space is not None and space not in CCFV3_SPACES:
        return False
    extent = np.asarray(context.shape) * np.asarray(context.resolution_um) / 1000.0
    return (
        context.orientation == "asr"
        and getattr(atlas, "atlas_name", "") != AUGMENTED_ATLAS
        and bool(np.allclose(extent, _CCFV3_EXTENT_MM, atol=0.026))
    )


def _borrowed_nissl(atlas: Any) -> np.ndarray:
    """The augmented atlas's template on *atlas*'s grid, zero outside its brain."""
    affine_transform = cast("Callable[..., np.ndarray]", ndimage.affine_transform)

    from langslice.core.atlas.load import load_atlas

    annotation = np.asarray(atlas.annotation)
    key = (str(getattr(atlas, "atlas_name", "?")), annotation.shape)

    def build(allocate: Allocate) -> np.ndarray:
        source = np.asarray(load_atlas(AUGMENTED_ATLAS).template)
        step = np.asarray(atlas_space_context(atlas).resolution_um) / 1000.0 / AUGMENTED_VOXEL_MM
        offset = 0.5 * step - 0.5 + np.array([AUGMENTED_AP_OFFSET_MM / AUGMENTED_VOXEL_MM, 0, 0])
        volume = allocate(annotation.shape, source.dtype)
        affine_transform(
            source,
            np.diag(step),
            offset=offset,
            output_shape=annotation.shape,
            order=1,
            output=volume,
        )
        for rows in slabs(annotation.shape, annotation.dtype.itemsize):
            volume[rows][annotation[rows] == 0] = 0
        return volume

    if key not in _borrowed:
        _borrowed[key] = built_volume(atlas, BORROWED_NISSL, build)
    return _borrowed[key]


def _real_images(atlas: Any) -> tuple[str, ...]:
    """The atlas's image names, without the :data:`NISSL` alias."""
    extra = getattr(atlas, "additional_references", None)
    names = (TEMPLATE, *(str(name) for name in (extra.keys() if extra is not None else ())))
    return (*names, BORROWED_NISSL) if _takes_borrowed_nissl(atlas) else names


def atlas_images(atlas: Any) -> tuple[str, ...]:
    """The atlas's image names: ``template``, its additional references in
    BrainGlobe's order, then the alias :data:`NISSL` (always accepted;
    :func:`default_image` says what it stands for).
    """
    return (*_real_images(atlas), NISSL)


def default_image(atlas: Any) -> str:
    """The real image name :data:`NISSL` stands for on *atlas*: the borrowed Nissl
    (:data:`BORROWED_NISSL`) where the atlas takes it; the template of
    ``ccfv3augmented_mouse_25um``; an additional reference whose name contains
    ``nissl``; else ``template``.
    """
    if _takes_borrowed_nissl(atlas):
        return BORROWED_NISSL
    if getattr(atlas, "atlas_name", "") == AUGMENTED_ATLAS:
        return TEMPLATE
    for name in _real_images(atlas):
        if "nissl" in name.lower():
            return name
    return TEMPLATE


def resolve_image(atlas: Any, name: str) -> str:
    """*name* as a real image name of *atlas*: :data:`NISSL` becomes
    :func:`default_image`; any other name must be one of the atlas's images
    (``ValueError`` names them).
    """
    if name == NISSL:
        return default_image(atlas)
    if name not in _real_images(atlas):
        raise ValueError(
            f"{getattr(atlas, 'atlas_name', 'This atlas')} has no image {name!r}; "
            f"its images: {', '.join(atlas_images(atlas))}"
        )
    return name


def atlas_volume(atlas: Any, name: str) -> np.ndarray:
    """The atlas image *name* (one of :func:`atlas_images`) as a volume on the
    atlas grid; ``ValueError`` names the images the atlas has."""
    name = resolve_image(atlas, name)
    if name == TEMPLATE:
        return np.asarray(atlas.template)
    if name == BORROWED_NISSL:
        return _borrowed_nissl(atlas)
    references: Mapping[str, object] = getattr(atlas, "additional_references", None) or {}
    return cached_volume(atlas, f"reference_{name}", lambda: np.asarray(references[name]))


def image_peak(atlas: Any, name: str) -> float:
    """The brightest voxel of the atlas image *name*, kept in the atlas disk cache: one
    process reads the whole volume for it, the others one number."""
    held = cached_volume(
        atlas,
        f"{name}_peak",
        lambda: np.array([np.max(atlas_volume(atlas, name), initial=0.0)], dtype=np.float64),
    )
    return float(held[0])
