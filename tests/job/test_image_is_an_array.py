"""A section image is used as its pixels (dogfood: Astra's `'<' not supported between 'Image' and
'int'`, and about 330 agent scripts unwrapping `.array`)."""

from __future__ import annotations

import numpy as np

from langslice.core.geometry.image import Image
from tests.slab_job import POSITIONS, slab_job


def test_an_image_is_its_pixels_to_numpy_and_its_grid_stays_with_it() -> None:
    pixels = np.arange(12, dtype=np.float32).reshape(3, 4)
    image = Image.from_spacing(pixels, (0.5, 0.5))
    assert np.array_equal(np.asarray(image), pixels)
    assert np.array_equal(image < 5, pixels < 5) and isinstance(image < 5, np.ndarray)
    assert image[1, 2] == pixels[1, 2]
    assert np.array_equal(image * 2 + image, pixels * 3)
    assert np.mean(image) == pixels.mean() and np.percentile(image, 50) == np.median(pixels)
    assert image.dtype == np.float32 and image.ndim == 2 and image.shape == (3, 4)
    assert image != "fixed" and not (image == "fixed")
    assert {image: 1}[image] == 1
    again = image.with_array(np.clip(image, 2, 5))
    assert isinstance(again, Image) and np.array_equal(again.affine, image.affine)


def test_a_section_image_and_a_raster_compare_and_threshold_without_unwrapping() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section("s1.png")
        image = section.image("preprocessed")
        tissue = image < 200
        assert tissue.shape == image.shape and tissue.dtype == bool
        raster = section.raster("preprocessed")
        assert np.asarray(raster).shape[:2] == raster.shape
        assert float(np.max(raster)) > float(np.min(raster))
