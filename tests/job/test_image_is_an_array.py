"""A section image gives its pixels to numpy (``np.asarray(image)``, ``image.array``) and keeps
its grid through ``with_array``."""

from __future__ import annotations

import numpy as np

from langslice.core.geometry.image import Image
from tests.slab_job import POSITIONS, slab_job


def test_an_image_is_its_pixels_to_numpy_and_its_grid_stays_with_it() -> None:
    pixels = np.arange(12, dtype=np.float32).reshape(3, 4)
    image = Image.from_spacing(pixels, (0.5, 0.5))
    assert np.array_equal(np.asarray(image), pixels) and image.shape == (3, 4)
    assert np.mean(image) == pixels.mean()
    again = image.with_array(np.clip(np.asarray(image), 2, 5))
    assert isinstance(again, Image) and np.array_equal(again.affine, image.affine)


def test_a_section_image_and_a_raster_give_numpy_their_pixels() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section("s1.png")
        image = section.image("preprocessed")
        tissue = np.asarray(image) < 200
        assert tissue.shape == image.shape and tissue.dtype == bool
        raster = section.raster("preprocessed")
        assert np.asarray(raster).shape[:2] == raster.shape
        assert float(np.max(raster)) > float(np.min(raster))
