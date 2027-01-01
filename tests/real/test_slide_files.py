"""Each slide reader on a real file of its format: the scenes, their sizes, channels and pixel
sizes as the scanner wrote them, and a section's pixels (read from the slide, or converted)
equal to what the reader reads.

The files are public test images (OpenSlide's test data, the Bio-Formats sample images, the
ABBA demo slide on Zenodo, IDR's OME-Zarr) kept outside the repository: the folder named by
``LANGSLICE_SLIDE_FILES`` holds them as listed in :data:`SLIDES`, and a file that is not there
is skipped. No test downloads one.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import starmap
from pathlib import Path

import numpy as np
import pytest
import tifffile

from langslice.core.sections.native import read_original
from langslice.core.sections.reading import read_pixel_size_um
from langslice.core.sections.slides import open_slide, section_scenes
from langslice.job.converting import full_copy, original_scene, section_images

pytestmark = pytest.mark.slow

FOLDER = os.environ.get("LANGSLICE_SLIDE_FILES", "")
LARGEST_CONVERTED_PX = 40_000_000


@dataclass(frozen=True)
class Slide:
    """A real slide and what its scanner says of its sections."""

    file: str
    sections: int
    first_size: tuple[int, int]
    channels: tuple[str, ...]
    pixel_size_um: float
    first_name: str = ""


SLIDES = (
    Slide("Aperio/CMU-1-Small-Region.svs", 1, (2220, 2967), ("rgb",), 0.499),
    Slide("Hamamatsu/CMU-1.ndpi", 1, (51200, 38144), ("rgb",), 0.456),
    Slide("Zeiss/Zeiss-5-Cropped.czi", 2, (20563, 20164), ("rgb",), 0.172),
    Slide("mixed/BF007.nd2", 1, (164, 156), ("",), 0.158),
    Slide("Leica-LIF/FRET.lif", 8, (1024, 1024), ("Cyan", "Red"), 0.0902, "423_001"),
    Slide("OME-Zarr/6001240.zarr", 1, (271, 275), ("LaminB1", "Dapi"), 0.3604),
    Slide("abba-demo/Slide_06/Slide_06.vsi", 9, (15371, 9442), ("", "", ""), 0.6444, "10x_01"),
)


def _path(slide: Slide) -> Path:
    path = Path(FOLDER, slide.file)
    if not FOLDER or not path.exists():
        pytest.skip(f"{slide.file} is not in LANGSLICE_SLIDE_FILES")
    return path


@pytest.mark.parametrize("slide", SLIDES, ids=lambda slide: Path(slide.file).suffix)
def test_a_real_slide_lists_its_sections_as_its_scanner_wrote_them(slide: Slide) -> None:
    """The sections, the first one's size, its channel count and names, and its pixel size."""
    reader = open_slide(_path(slide))
    try:
        scenes = section_scenes(reader.scenes)
    finally:
        reader.close()
    assert len(scenes) == slide.sections
    first = scenes[0]
    assert first.size == slide.first_size
    assert len(first.channels) == len(slide.channels)
    assert all(
        not want or got == want for got, want in zip(first.channels, slide.channels, strict=True)
    )
    assert first.pixel_size_um == pytest.approx(slide.pixel_size_um, rel=5e-3)
    if slide.first_name:
        assert first.name == slide.first_name


@pytest.mark.parametrize("slide", SLIDES, ids=lambda slide: Path(slide.file).suffix)
def test_a_real_slide_s_smallest_section_converts_to_what_its_reader_reads(
    slide: Slide, tmp_path: Path
) -> None:
    """The converted file holds the reader's pixels (JPEG-close for RGB; one channel as one
    plane), at the slide's pixel size."""
    path = _path(slide)
    reader = open_slide(path)
    try:
        scenes = section_scenes(reader.scenes)
        scene = min(scenes, key=lambda item: item.size[0] * item.size[1])
        if scene.size[0] * scene.size[1] > LARGEST_CONVERTED_PX:
            pytest.skip(f"{slide.file}: its smallest section is too big to convert here")
        planes = 1 if scene.rgb else len(scene.channels)
        expected = np.stack(
            [reader.window(scene, plane, (0, 0, *scene.size)) for plane in range(planes)]
        )
    finally:
        reader.close()
    converted = section_images([str(path)], tmp_path).images
    index = [item.index for item in scenes].index(scene.index)
    original = original_scene(converted[index])
    if original is not None:
        read = read_original(original, (0, 0, *scene.size)).pages
        assert all(starmap(np.array_equal, zip(read, expected, strict=True)))
    with tifffile.TiffFile(full_copy(converted[index])) as tif:
        written = tif.series[0].levels[0].asarray()
    expected = expected[0] if scene.rgb or planes == 1 else expected
    assert written.shape == expected.shape
    if scene.rgb:
        assert np.abs(written.astype(int) - expected.astype(int)).mean() < 3.0
    else:
        assert np.array_equal(written, expected.astype(written.dtype))
    written_um = read_pixel_size_um(full_copy(converted[index]))
    assert written_um == pytest.approx(slide.pixel_size_um, rel=5e-3)


def test_a_czi_s_colours_are_red_green_blue() -> None:
    """bioio-czi gives a CZI's colour samples in the file's blue-green-red order; the reader
    turns them round, so a block reads as Bio-Formats reads it (but for the fill outside the
    scanned tiles, black in one and white in the other)."""
    path = _path(SLIDES[2])
    from bioio_bioformats import Reader

    reader = open_slide(path)
    try:
        scene = reader.scenes[1]
        ours = reader.window(scene, 0, (0, 1000, scene.size[0], 1200))
    finally:
        reader.close()
    formats = Reader(path)
    formats.set_scene(1)
    rows = slice(1000, 1200)
    theirs = np.asarray(formats.get_image_dask_data("YXS", T=0, C=0, Z=0, Y=rows))
    same = (ours == theirs[..., :3]).all(axis=-1).mean()
    turned = (ours[..., ::-1] == theirs[..., :3]).all(axis=-1).mean()
    assert same > 0.99 and turned < 0.5
