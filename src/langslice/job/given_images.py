"""What a script gives as a registration's fixed or moving image: a name, an ``Image``, or an
array, read the one way every call reads them (``register``, the named engines,
``section.fixed_space``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform, Transform, resample
from langslice.core.refusal import RefusalCode, RefusedError

if TYPE_CHECKING:
    from langslice.core.atlas.planes import SlicePlane
    from langslice.job.section import Section


def picked(value: Any, section: Section, plane: SlicePlane) -> Any:
    """*value* for *section* at *plane*: its entry for a dict of section ids, its call
    ``value(section, plane)`` for a callable (not an ``Image`` or a ``Transform``)."""
    held = value.get(section.id) if isinstance(value, dict) else value
    if callable(held) and not isinstance(held, (Image, Transform)):
        return held(section, plane)
    return held


def fixed_image_from(value: Any, section: Section) -> Image:
    """*value* as a fixed image of *section*, in its millimetres: an ``Image`` as it is, a section
    image's name, a list of names stacked as channels, or an array on the fixed image grid
    (``BAD_ARGUMENT`` for another shape)."""
    if isinstance(value, Image):
        return value
    if isinstance(value, str):
        return section.image(value)
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, str) for v in value):
        first = section.image(value[0])
        layers = [first.array, *(section.image(name).array for name in value[1:])]
        return first.with_array(np.stack(layers, axis=-1))
    array = np.asarray(value)
    step = section.spacing_mm
    width, height = section.fixed_size
    if array.shape[:2] != (height, width):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"a fixed array is on the fixed image grid, ({height}, {width}); got {array.shape}",
        )
    return Image.from_spacing(array, (step, step))


def moving_image_from(value: Any, section: Section, plane: SlicePlane) -> Image:
    """*value* as a moving image at *plane*, in atlas micrometres: an ``Image`` as it is, an
    array on the plane's native pixels (``job.atlas.reslice(plane)``'s shape, channels last
    allowed) placed as that reslice is, else ``job.atlas.reslice(plane, value)`` (an atlas
    image's name, ``annotation`` or a volume on the atlas grid)."""
    from langslice.job.atlas import Atlas

    if isinstance(value, Image):
        return value
    atlas = Atlas(section.reach.run, section.reach.records)
    if isinstance(value, str):
        return atlas.reslice(plane, value)
    array = np.asarray(value)
    if array.shape == atlas.shape:
        return atlas.reslice(plane, array)
    grid = atlas.reslice(plane, "annotation")
    if array.ndim not in (2, 3) or array.shape[:2] != grid.shape[:2]:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"a moving array is a volume on the atlas grid {atlas.shape} or an image on the "
            f"plane's native pixels {grid.shape[:2]}; got {array.shape}",
        )
    return grid.with_array(array)


def fixed_on_grid(value: Any, section: Section) -> Image:
    """:func:`fixed_image_from` on the section's fixed image grid: an ``Image`` on another grid of
    the section's millimetres is resampled onto it (linearly, 0 off it)."""
    image = fixed_image_from(value, section)
    width, height = section.fixed_size
    step = section.spacing_mm
    grid = Image.grid((height, width), np.diag([step, step, 1.0]))
    if image.shape == grid.shape and np.allclose(image.affine, grid.affine):
        return image
    return resample(image, AffineTransform.identity(2), grid)


def moving_on_plane(value: Any, section: Section, plane: SlicePlane) -> Image:
    """:func:`moving_image_from` on *plane*'s native pixels: an ``Image`` on another grid of the
    atlas's micrometres is resampled onto them (linearly, 0 off it)."""
    from langslice.job.atlas import Atlas

    image = moving_image_from(value, section, plane)
    if not isinstance(value, Image):
        return image
    grid = Atlas(section.reach.run, section.reach.records).reslice(plane, "annotation")
    if image.shape[:2] == grid.shape[:2] and np.allclose(image.affine, grid.affine):
        return image
    return resample(image, AffineTransform.identity(3), grid)
