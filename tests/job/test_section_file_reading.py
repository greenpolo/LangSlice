"""A section file is read without a second copy of its pixels: a page that is not 8-bit is
stretched a band of rows at a time, a grey image is downsampled before it is made RGB and a
decoded file is not copied again. Each gives the pixels of the whole-image arithmetic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile
from PIL import Image, ImageFile

from langslice.core.sections.reading import (
    channel_planes,
    normalize_image,
    read_pages,
    read_working_image,
    read_working_pages,
)

LANCZOS = Image.Resampling.LANCZOS


def noise(shape: tuple[int, ...], dtype: Any, seed: int = 0) -> np.ndarray:
    """Values over a wide part of *dtype*'s range, the least in the last row and the greatest
    in the first, so that the two are found in different bands of rows."""
    rng = np.random.default_rng(seed)
    if np.issubdtype(dtype, np.floating):
        values = rng.normal(40.0, 900.0, shape).astype(dtype)
        low, high = -9000.5, 12000.25
    else:
        info = np.iinfo(dtype)
        low, high = max(info.min, -30000), min(info.max, 60000)
        values = rng.integers(low + 1, high, shape).astype(dtype)
    values[-1, 3] = low
    values[0, 5] = high
    return values


def stretched_whole(values: np.ndarray) -> np.ndarray:
    """*values* stretched from its own range to 8-bit with the whole array held as float32."""
    as_float = np.asarray(values).astype(np.float32)
    low, high = float(as_float.min()), float(as_float.max())
    if not high > low:
        return np.zeros(as_float.shape, dtype=np.uint8)
    return ((as_float - low) / (high - low) * 255.0).astype(np.uint8)


def rgb_then_shrunk(image: Image.Image, max_edge: int) -> Image.Image:
    """*image* made RGB at full size and only then downsampled to *max_edge*."""
    made = image.convert("RGB")
    if max(made.size) <= max_edge:
        return made
    scale = max_edge / float(max(made.size))
    size = (max(1, round(made.width * scale)), max(1, round(made.height * scale)))
    return made.resize(size, LANCZOS, reducing_gap=3.0)


def same_picture(image: Image.Image, expected: Image.Image) -> bool:
    return (
        image.mode == expected.mode
        and image.size == expected.size
        and image.tobytes() == expected.tobytes()
    )


@pytest.mark.parametrize(
    "dtype", [np.uint16, np.int16, np.int32, np.uint32, np.float32, np.float64, np.float16]
)
def test_a_page_stretched_in_bands_has_the_values_of_the_page_stretched_whole(dtype: Any) -> None:
    page = noise((1100, 1000), dtype)
    names, planes = channel_planes([page])
    assert names == ("gray",)
    assert planes[0].dtype == np.uint8
    assert planes[0].min() == 0
    assert planes[0].max() == 255
    assert np.array_equal(planes[0], stretched_whole(page))


def test_a_colour_page_is_stretched_over_its_three_planes_together() -> None:
    page = noise((700, 600, 3), np.uint16)
    page[..., 1] //= 3
    names, planes = channel_planes([page])
    expected = stretched_whole(page)
    assert names == ("red", "green", "blue")
    for index, plane in enumerate(planes):
        assert np.array_equal(plane, expected[..., index])
    assert planes[1].max() < 255


def test_a_page_of_one_value_is_black() -> None:
    names, planes = channel_planes([np.full((40, 50), 1234, dtype=np.uint16)])
    assert names == ("gray",)
    assert not planes[0].any()


def test_8_bit_pages_are_their_own_channels() -> None:
    pages = [noise((60, 80), np.uint8, seed) for seed in (1, 2, 3)]
    names, planes = channel_planes(pages)
    assert names == ("ch1", "ch2", "ch3")
    for plane, page in zip(planes, pages, strict=True):
        assert plane.flags.c_contiguous
        assert np.array_equal(plane, page)


@pytest.mark.parametrize("max_edge", [3072, 700, 300, 90])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_a_grey_tiff_read_at_working_size_has_the_pixels_of_its_rgb_copy_shrunk(
    tmp_path: Path, dtype: Any, max_edge: int
) -> None:
    page = noise((1100, 1300), dtype, seed=4)
    path = tmp_path / "grey.tif"
    tifffile.imwrite(path, page)
    image, factor = read_working_image(path, max_edge=max_edge)
    grey = page if dtype == np.uint8 else stretched_whole(page)
    assert same_picture(image, rgb_then_shrunk(Image.fromarray(grey), max_edge))
    assert factor == 1300 / image.width


@pytest.mark.parametrize("max_edge", [3072, 500, 120])
@pytest.mark.parametrize(
    ("name", "mode"),
    [
        ("grey.png", "L"),
        ("grey.jpg", "L"),
        ("colour.png", "RGB"),
        ("clear.png", "RGBA"),
        ("palette.png", "P"),
        ("deep.png", "I;16"),
        ("float.tif", "F"),
    ],
)
def test_a_file_pil_decodes_has_the_pixels_of_its_rgb_copy_shrunk(
    tmp_path: Path, name: str, mode: str, max_edge: int
) -> None:
    path = tmp_path / name
    if mode == "I;16":
        Image.fromarray(noise((900, 1250), np.uint16, seed=6)).save(path)
    elif mode == "F":
        Image.fromarray(noise((900, 1250), np.float32, seed=6)).save(path)
    else:
        colour = Image.fromarray(noise((900, 1250, 3), np.uint8, seed=6))
        colour.convert(mode).save(path)
    image, factor = read_working_image(path, max_edge=max_edge)
    with Image.open(path) as handle:
        if handle.format == "JPEG":
            handle.draft("RGB", (max_edge, max_edge))
        whole = handle.copy()
    if mode in ("I;16", "F"):
        whole = Image.fromarray(stretched_whole(np.asarray(whole)))
    assert same_picture(image, rgb_then_shrunk(whole, max_edge))
    assert factor == 1250 / image.width


@pytest.mark.parametrize("max_edge", [3072, 200])
def test_a_working_copy_is_its_own_picture_once_the_file_is_gone(
    tmp_path: Path, max_edge: int
) -> None:
    path = tmp_path / "colour.png"
    colour = Image.fromarray(noise((400, 500, 3), np.uint8, seed=8))
    colour.save(path)
    image, _factor = read_working_image(path, max_edge=max_edge)
    path.unlink()
    assert not isinstance(image, ImageFile.ImageFile)
    assert same_picture(image, rgb_then_shrunk(colour, max_edge))


def test_the_pages_of_a_file_pil_decodes_are_its_pixels_once_the_file_is_gone(
    tmp_path: Path,
) -> None:
    path = tmp_path / "colour.png"
    pixels = noise((300, 400, 3), np.uint8, seed=9)
    Image.fromarray(pixels).save(path)
    pages = read_pages(path)
    path.unlink()
    assert len(pages) == 1
    assert np.array_equal(pages[0], pixels)


@pytest.mark.parametrize("max_edge", [3072, 400])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_the_working_pages_of_a_stack_are_its_channels_stretched_and_shrunk(
    tmp_path: Path, dtype: Any, max_edge: int
) -> None:
    stack = np.stack([noise((1050, 1100), dtype, seed) for seed in (11, 12, 13)])
    stack[1] //= 2
    path = tmp_path / "channels.tif"
    tifffile.imwrite(path, stack, photometric="minisblack")
    pages, factor = read_working_pages(path, max_edge=max_edge)
    assert len(pages) == 3
    for page, channel in zip(pages, stack, strict=True):
        grey = Image.fromarray(channel if dtype == np.uint8 else stretched_whole(channel))
        if max(grey.size) > max_edge:
            scale = max_edge / float(max(grey.size))
            size = (round(grey.width * scale), round(grey.height * scale))
            grey = grey.resize(size, LANCZOS, reducing_gap=3.0)
        assert page.dtype == np.uint8
        assert page.flags.c_contiguous
        assert np.array_equal(page, np.asarray(grey))
    assert factor == 1100 / pages[0].shape[1]


def test_normalizing_leaves_the_source_as_it_was() -> None:
    colour = Image.fromarray(noise((30, 40, 3), np.uint8))
    deep = Image.fromarray(noise((30, 40), np.uint16))
    before = deep.tobytes()
    assert normalize_image(colour) is colour
    made = normalize_image(deep)
    assert made.mode == "RGB"
    assert deep.mode == "I;16"
    assert deep.tobytes() == before
    assert np.array_equal(np.asarray(made)[..., 0], stretched_whole(np.asarray(deep)))
