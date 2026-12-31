"""What a script gives as a registration's fixed or moving image: a name, an ``Image``, or an
array, read the one way every call reads them (``register`` and the named engines)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.refusal import RefusedError

if TYPE_CHECKING:
    from langslice.core.atlas.planes import SlicePlane
    from langslice.job.section import Section


FixedGiven = Image | str | Sequence[str] | np.ndarray
"""A fixed image: an ``Image``, a section image's name, names stacked as channels, or an array on
the fixed image grid (channels last)."""

MovingGiven = Image | str | np.ndarray
"""A moving image: an ``Image``, an atlas image's name, ``annotation``, a volume on the atlas grid,
or an array on the plane's native pixels (channels last)."""


def fixed_image_from(value: FixedGiven, section: Section) -> Image:
    """*value* as a fixed image of *section*, in its millimetres (an ``Image`` as it is)."""
    if isinstance(value, Image):
        return value
    if isinstance(value, str):
        return section.image(value)
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, str) for v in value):
        layers = [section.image(str(name)) for name in value]
        return layers[0].with_array(np.stack([layer.array for layer in layers], axis=-1))
    array = np.asarray(value)
    width, height = section.fixed_size
    if array.shape[:2] != (height, width):
        raise RefusedError(
            f"a fixed array is on the fixed image grid, ({height}, {width}); got {array.shape}",
        )
    return Image.from_spacing(array, (section.spacing_mm, section.spacing_mm))


def moving_image_from(value: MovingGiven, section: Section, plane: SlicePlane) -> Image:
    """*value* as a moving image at *plane*, in atlas micrometres: an ``Image`` as it is, an
    array on the plane's native pixels, else ``job.atlas.reslice(plane, value)``."""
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
            f"a moving array is a volume on the atlas grid {atlas.shape} or an image on the "
            f"plane's native pixels {grid.shape[:2]}; got {array.shape}",
        )
    return grid.with_array(array)


def fixed_on_grid(value: FixedGiven, section: Section) -> Image:
    """:func:`fixed_image_from`, refused for an ``Image`` off the section's fixed image grid."""
    image = fixed_image_from(value, section)
    width, height = section.fixed_size
    step = section.spacing_mm
    grid = np.diag([step, step, 1.0])
    on_grid = image.affine.shape == (3, 3) and np.allclose(image.affine, grid)
    if image.shape[:2] != (height, width) or not on_grid:
        raise RefusedError(f"the fixed image is on the fixed image grid, ({height}, {width})")
    return image


def moving_on_plane(value: MovingGiven, section: Section, plane: SlicePlane) -> Image:
    """:func:`moving_image_from`, refused for an ``Image`` off *plane*'s native pixels."""
    from langslice.job.atlas import Atlas

    image = moving_image_from(value, section, plane)
    if not isinstance(value, Image):
        return image
    grid = Atlas(section.reach.run, section.reach.records).reslice(plane, "annotation")
    if image.shape[:2] != grid.shape[:2] or not np.allclose(image.affine, grid.affine):
        raise RefusedError(f"the moving image is on the plane's native pixels {grid.shape[:2]}")
    return image
