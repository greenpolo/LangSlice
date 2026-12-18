"""Opening a job makes each section's ``preprocessed`` image on threads: as many files at once as
there are cores, and no more than the free memory holds, so a folder of whole-slide scans opens
on a small computer and the images are the same however many are opened together.
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import tifffile
from PIL import Image

from langslice.core.sections import images
from langslice.core.sections.images import OPENED_TOGETHER, opened_together
from langslice.core.sections.reading import (
    decoded_pixels,
    read_working_image,
    working_size,
)
from langslice.runtime.machine import GIB
from tests.slab_job import POSITIONS, slab_job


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


@pytest.fixture
def scans(tmp_path: Path) -> list[str]:
    """Six PNG files of a million pixels each."""
    paths = [tmp_path / f"s{index}.png" for index in range(6)]
    for path in paths:
        Image.fromarray(gray(1000, 1000)).save(path, compress_level=1)
    return [str(path) for path in paths]


def test_files_are_opened_a_thread_each_while_memory_holds_them(scans: list[str]) -> None:
    with (
        mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "4"}),
        mock.patch.object(images, "free_memory_gib", return_value=64.0),
    ):
        assert opened_together(scans) == 4
        assert opened_together(scans[:2]) == 2
        assert opened_together(scans[:1]) == 1
    with (
        mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "32"}),
        mock.patch.object(images, "free_memory_gib", return_value=64.0),
    ):
        assert opened_together(scans) == len(scans)


def test_no_more_files_are_opened_at_once_than_fit_in_the_free_memory(scans: list[str]) -> None:
    one_file = OPENED_TOGETHER.bytes_per_pixel * 1000 * 1000
    for fit in (1, 2, 3):
        free_gib = (fit + 0.5) * one_file / OPENED_TOGETHER.free_share / GIB
        with (
            mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "8"}),
            mock.patch.object(images, "free_memory_gib", return_value=free_gib),
        ):
            assert opened_together(scans) == fit
    with (
        mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "8"}),
        mock.patch.object(images, "free_memory_gib", return_value=0.0001),
    ):
        assert opened_together(scans) == 1


def test_the_largest_file_decides_and_unknown_memory_or_sizes_leave_the_threads(
    scans: list[str], tmp_path: Path
) -> None:
    Image.fromarray(gray(4000, 1000)).save(tmp_path / "tall.png", compress_level=1)
    with_tall = [*scans, str(tmp_path / "tall.png")]
    one_file = OPENED_TOGETHER.bytes_per_pixel * 1000 * 1000
    free_gib = 8.5 * one_file / OPENED_TOGETHER.free_share / GIB
    with mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "8"}):
        with mock.patch.object(images, "free_memory_gib", return_value=free_gib):
            assert opened_together(scans) == 6
            assert opened_together(with_tall) == 2
        with mock.patch.object(images, "free_memory_gib", return_value=None):
            assert opened_together(with_tall) == 7
        unreadable = [str(tmp_path / "missing-a.png"), str(tmp_path / "missing-b.png")]
        with mock.patch.object(images, "free_memory_gib", return_value=0.0001):
            assert opened_together(unreadable) == 2


def test_the_opening_images_are_the_same_opened_together_or_in_turn() -> None:
    def opened(free_gib: float) -> dict[str, bytes]:
        with (
            mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "8"}),
            mock.patch.object(images, "free_memory_gib", return_value=free_gib),
            slab_job(positions=POSITIONS) as job,
        ):
            return {
                section.id: np.asarray(section.image("preprocessed")).tobytes()
                for section in job.sections
            }

    together, in_turn = opened(64.0), opened(0.0001)
    assert list(together) == list(POSITIONS)
    assert together == in_turn
