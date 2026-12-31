"""A section's working size comes from its file's header: pictures, fits and maps ask the
workspace for it and decode nothing, and it is the size the working copy has when it is read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import tifffile
from PIL import Image

import langslice
from langslice.core import workspace as workspace_module
from langslice.core.sections.reading import read_working_image, working_size
from langslice.verbs.handle import opened_behind
from tests.slab_job import POSITIONS, slab_job


def ramp(height: int, width: int, dtype: Any = np.uint8) -> np.ndarray:
    """A grey ramp of *height* by *width* pixels over the whole range of *dtype*."""
    top = np.iinfo(dtype).max
    return np.linspace(0, top, width).astype(dtype)[None, :].repeat(height, axis=0)


def png(path: Path) -> None:
    Image.fromarray(np.stack([ramp(300, 400)] * 3, axis=-1)).save(path)


def large_png(path: Path) -> None:
    Image.fromarray(ramp(2000, 4000)).save(path, compress_level=1)


def jpeg(path: Path) -> None:
    Image.fromarray(np.stack([ramp(700, 900)] * 3, axis=-1)).save(path, quality=40)


def flat_tiff(path: Path) -> None:
    tifffile.imwrite(path, ramp(500, 700, np.uint16))


def pyramid(path: Path) -> None:
    full = ramp(4096, 8192)
    with tifffile.TiffWriter(path) as tif:
        tif.write(full, subifds=2, tile=(256, 256))
        tif.write(full[::2, ::2], subfiletype=1, tile=(256, 256))
        tif.write(full[::4, ::4], subfiletype=1, tile=(256, 256))


def pages(path: Path) -> None:
    tifffile.imwrite(path, np.stack([ramp(400, 600, np.uint16)] * 3), photometric="minisblack")


@pytest.mark.parametrize(
    ("write", "name"),
    [
        (png, "small.png"),
        (large_png, "large.png"),
        (jpeg, "photo.jpg"),
        (flat_tiff, "flat.tif"),
        (pyramid, "scan.tif"),
        (pages, "channels.tif"),
    ],
)
def test_the_header_gives_the_size_and_factor_the_working_copy_is_read_at(
    tmp_path: Path, write: Any, name: str
) -> None:
    path = tmp_path / name
    write(path)
    image, factor = read_working_image(path)
    assert working_size(path) == (image.size, factor)


def test_a_drafted_jpeg_and_a_downsampled_file_have_the_size_their_headers_give(
    tmp_path: Path,
) -> None:
    Image.fromarray(np.stack([ramp(3000, 4000)] * 3, axis=-1)).save(tmp_path / "a.jpg", quality=30)
    image, factor = read_working_image(tmp_path / "a.jpg", max_edge=1000)
    assert working_size(tmp_path / "a.jpg", max_edge=1000) == (image.size, factor)
    assert (image.size, factor) == ((1000, 750), 4.0)


def test_a_pyramid_is_read_at_its_working_level_and_a_file_that_is_no_image_has_no_size(
    tmp_path: Path,
) -> None:
    pyramid(tmp_path / "scan.tif")
    assert working_size(tmp_path / "scan.tif") == ((2048, 1024), 4.0)
    (tmp_path / "notes.png").write_text("not an image", encoding="utf-8")
    assert working_size(tmp_path / "notes.png") is None
    assert working_size(tmp_path / "missing.png") is None


def test_pictures_and_section_images_are_made_without_reading_the_working_copy() -> None:
    names = list(POSITIONS)

    def drawn(job: Any) -> list[bytes]:
        looked = [
            *job.look(mode="overlay", sections=names).pictures,
            *job.look(mode="section", sections=names).pictures,
            *job.look(mode="section", sections=names[-1:], zoom=[100, 100, 400, 400]).pictures,
        ]
        pictures = [np.asarray(picture.image).tobytes() for picture in looked]
        images = [np.asarray(section.image("preprocessed")).tobytes() for section in job.sections]
        rasters = [section.raster(um_per_px=50.0).array.tobytes() for section in job.sections]
        return [*pictures, *images, *rasters]

    with slab_job(positions=POSITIONS) as job:
        with mock.patch.object(workspace_module, "read_working_image", side_effect=AssertionError):
            unread = drawn(job)
    with slab_job(positions=POSITIONS) as job:
        read = drawn(job)
    assert len(unread) > 2 * len(names)
    assert unread == read


def test_the_workspace_gives_the_size_of_the_copy_it_reads() -> None:
    with slab_job(positions=POSITIONS) as job:
        workspace = opened_behind(job).job.workspace
        for name in POSITIONS:
            copy, factor = read_working_image(workspace.image_path(name))
            assert workspace.working_size(name) == (copy.size, factor)


def test_a_file_whose_header_does_not_say_is_read_for_its_size() -> None:
    with slab_job(positions=POSITIONS) as job:
        name = next(iter(POSITIONS))
        known = opened_behind(job).job.workspace.working_size(name)
        with mock.patch.object(workspace_module, "working_size", return_value=None):
            workspace = opened_behind(langslice.open_job(job.folder)).job.workspace
            assert workspace.working_size(name) == known
