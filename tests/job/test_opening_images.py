"""A section's file is decoded at the size its working copy is read at: a large JPEG at its
draft scale and a pyramid at the level the working copy is read from."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from langslice.core.sections.reading import (
    decoded_pixels,
    read_working_image,
    working_size,
)


def gray(height: int, width: int) -> np.ndarray:
    """A grey ramp of *height* by *width* pixels, 8-bit RGB."""
    ramp = np.linspace(0, 255, width, dtype=np.uint8)[None, :].repeat(height, axis=0)
    return np.stack([ramp] * 3, axis=-1)


def test_a_png_is_decoded_whole_and_a_large_jpeg_at_its_draft_scale(tmp_path: Path) -> None:
    Image.fromarray(gray(300, 400)).save(tmp_path / "small.png")
    Image.fromarray(gray(3000, 4000)).save(tmp_path / "large.jpg", quality=30)
    assert decoded_pixels(tmp_path / "small.png") == 300 * 400
    assert decoded_pixels(tmp_path / "large.jpg") == 3000 * 4000
    assert decoded_pixels(tmp_path / "large.jpg", max_edge=1000) == 1500 * 2000
    read, factor = read_working_image(tmp_path / "large.jpg", max_edge=1000)
    assert (read.size, factor) == working_size(tmp_path / "large.jpg", max_edge=1000)
    assert read.size == (1000, 750)


def test_a_pyramid_is_decoded_at_the_level_the_working_copy_is_read_from(tmp_path: Path) -> None:
    path = tmp_path / "scan.tif"
    full = gray(4096, 8192)[..., 0]
    with tifffile.TiffWriter(path) as tif:
        tif.write(full, subifds=2, tile=(256, 256))
        tif.write(full[::2, ::2], subfiletype=1, tile=(256, 256))
        tif.write(full[::4, ::4], subfiletype=1, tile=(256, 256))
    assert decoded_pixels(path) == 2048 * 1024
    read, factor = read_working_image(path)
    assert read.size == (2048, 1024) and factor == 4.0


def test_a_file_that_is_no_image_has_no_decoded_pixels(tmp_path: Path) -> None:
    (tmp_path / "notes.png").write_text("not an image", encoding="utf-8")
    assert decoded_pixels(tmp_path / "notes.png") is None
    assert decoded_pixels(tmp_path / "missing.png") is None
