"""The atlas's own images: its template and every additional reference it ships.

An atlas image is a grayscale volume on the atlas's own grid. BrainGlobe
atlases carry one ``template`` and may carry any number of additional
references (another modality or stain on the same grid, e.g.
``ccfv3augmented_mouse``'s single-animal Nissl, DeMBA's MRI, light-sheet and
STPT templates). LangSlice offers exactly these, under BrainGlobe's own
names, to the agent's pictures and fits. One addition: an Allen
CCFv3 atlas also gets :data:`BORROWED_NISSL` (below).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import numpy as np
from scipy import ndimage

from langslice.core.atlas.disk_cache import cached_volume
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

    def build() -> np.ndarray:
        source = np.asarray(load_atlas(AUGMENTED_ATLAS).template)
        step = np.asarray(atlas_space_context(atlas).resolution_um) / 1000.0 / AUGMENTED_VOXEL_MM
        offset = 0.5 * step - 0.5 + np.array([AUGMENTED_AP_OFFSET_MM / AUGMENTED_VOXEL_MM, 0, 0])
        volume = affine_transform(
            source,
            np.diag(step),
            offset=offset,
            output_shape=annotation.shape,
            order=1,
            output=source.dtype,
        )
        volume[annotation == 0] = 0
        return volume

    if key not in _borrowed:
        _borrowed[key] = cached_volume(atlas, BORROWED_NISSL, build)
    return _borrowed[key]


def _own_images(atlas: Any) -> tuple[str, ...]:
    """The atlas's real image names, without the :data:`NISSL` alias."""
    extra = getattr(atlas, "additional_references", None)
    names = (TEMPLATE, *(str(name) for name in (extra.keys() if extra is not None else ())))
    return (*names, BORROWED_NISSL) if _takes_borrowed_nissl(atlas) else names


def atlas_images(atlas: Any) -> tuple[str, ...]:
    """The atlas's image names: ``template``, then its additional references
    in BrainGlobe's order, then the alias :data:`NISSL` (always accepted;
    :func:`default_image` says what it stands for)."""
    return (*_own_images(atlas), NISSL)


def default_image(atlas: Any) -> str:
    """The real image name :data:`NISSL` stands for on *atlas*: the borrowed
    Nissl (:data:`BORROWED_NISSL`) where the atlas takes it; the template of
    ``ccfv3augmented_mouse_25um`` (itself a Nissl); an additional reference
    whose name contains ``nissl``; else ``template``."""
    if _takes_borrowed_nissl(atlas):
        return BORROWED_NISSL
    if getattr(atlas, "atlas_name", "") == AUGMENTED_ATLAS:
        return TEMPLATE
    for name in _own_images(atlas):
        if "nissl" in name.lower():
            return name
    return TEMPLATE


def nissl_note(atlas: Any, asked: str) -> str | None:
    """What the reply says when *asked* is the default :data:`NISSL` and the atlas's template IS
    a Nissl (``ccfv3augmented_mouse_25um``): the request was honoured, not replaced. None for
    any other name or atlas."""
    if (
        asked == NISSL
        and default_image(atlas) == TEMPLATE
        and getattr(atlas, "atlas_name", "") == AUGMENTED_ATLAS
    ):
        return (
            'your default "nissl" request was honoured: this atlas\'s template is a '
            "Nissl (the Blue Brain averaged Nissl)"
        )
    return None


def resolve_image(atlas: Any, name: str) -> str:
    """*name* as a real image name of *atlas*: :data:`NISSL` becomes
    :func:`default_image`; any other name must be one of the atlas's images.
    ``ValueError`` names the images the atlas has."""
    if name == NISSL:
        return default_image(atlas)
    if name not in _own_images(atlas):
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
    extra = getattr(atlas, "additional_references", None)
    references: Mapping[str, object] = extra or {}
    return cached_volume(atlas, f"reference_{name}", lambda: np.asarray(references[name]))


INTENSITY_PERCENTILE = 99.5


def normalize_intensity(image: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] by a high percentile inside *region* (zero stays zero)."""
    values = image[region & (image > 0)]
    top = float(np.percentile(values, INTENSITY_PERCENTILE)) if values.size else 0.0
    if top <= 0:
        return np.zeros(image.shape, dtype=np.float32)
    return np.clip(image / top, 0.0, 1.0).astype(np.float32)
