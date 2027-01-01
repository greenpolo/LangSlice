"""Each shortcut in reading a section gives the pixels of the plain read: a file read at working
size is its whole image stretched to 8 bits, made RGB and only then shrunk, and its header gives
the size that copy has; pictures are the same with the images kept in memory or dropped; and a
job opened again draws from its kept renders until the image file changes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import tifffile
from PIL import Image

import langslice
from langslice.core import workspace as workspace_module
from langslice.core.sections.reading import read_working_image, working_copy, working_size
from langslice.core.workspace import KEPT_FILES
from tests.slab_job import POSITIONS, slab_job

GREY = {"grey8.tif": np.uint8, "grey16.tif": np.uint16, "signed.tif": np.int32}
GREY |= {"float.tif": np.float32, "deep.png": np.uint16}
COLOURED = {"colour.png": "RGB", "clear.png": "RGBA", "palette.png": "P"}


def noise(shape: tuple[int, ...], dtype: Any, seed: int = 0) -> np.ndarray:
    """Values over a wide part of *dtype*'s range, the least and greatest far apart in rows."""
    rng = np.random.default_rng(seed)
    if np.issubdtype(dtype, np.floating):
        values, low, high = rng.normal(40.0, 900.0, shape).astype(dtype), -9000.5, 12000.25
    else:
        info = np.iinfo(dtype)
        low, high = max(info.min, -30000), min(info.max, 60000)
        values = rng.integers(low + 1, high, shape).astype(dtype)
    values[-1, 3], values[0, 5] = low, high
    return values


def stretched(values: np.ndarray) -> np.ndarray:
    held = np.asarray(values).astype(np.float32)
    return ((held - held.min()) / (held.max() - held.min()) * 255.0).astype(np.uint8)


def shrunk(image: Image.Image, max_edge: int) -> Image.Image:
    if max(image.size) <= max_edge:
        return image
    scale = max_edge / float(max(image.size))
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS, reducing_gap=3.0)


def written(path: Path) -> np.ndarray:
    """A noisy image written to *path* as its name says; its pixels as a plain read gives them."""
    if path.name in COLOURED:
        Image.fromarray(noise((900, 1250, 3), np.uint8, 6)).convert(COLOURED[path.name]).save(path)
        with Image.open(path) as handle:
            return np.asarray(handle.convert("RGB"))
    page = noise((900, 1250), GREY[path.name], seed=4)
    if path.suffix == ".tif":
        tifffile.imwrite(path, page)
    else:
        Image.fromarray(page).save(path)
    return page if page.dtype == np.uint8 else stretched(page)


@pytest.mark.parametrize("max_edge", [3072, 300])
@pytest.mark.parametrize("name", [*GREY, *COLOURED])
def test_a_file_read_at_working_size_is_its_plain_read_made_rgb_and_shrunk(
    tmp_path: Path, name: str, max_edge: int
) -> None:
    path = tmp_path / name
    expected = shrunk(Image.fromarray(written(path)).convert("RGB"), max_edge)
    image, factor = read_working_image(path, max_edge=max_edge)
    assert image.mode == "RGB" and image.tobytes() == expected.tobytes()
    assert factor == 1250 / image.width
    assert working_size(path, max_edge=max_edge) == (image.size, factor)
    path.unlink()
    assert image.tobytes() == expected.tobytes()


def test_the_pages_of_a_stack_are_its_channels_stretched_and_shrunk(tmp_path: Path) -> None:
    stack = np.stack([noise((1050, 1100), np.uint16, seed) for seed in (11, 12, 13)])
    tifffile.imwrite(tmp_path / "channels.tif", stack, photometric="minisblack")
    held = working_copy(tmp_path / "channels.tif", max_edge=400)
    assert len(held.planes) == 3 and held.factor == 1100 / held.planes[0].shape[1]
    for page, channel in zip(held.planes, stack, strict=True):
        assert np.array_equal(page, np.asarray(shrunk(Image.fromarray(stretched(channel)), 400)))


def drawn(job: Any) -> list[bytes]:
    looked = [job.look(mode=mode, sections=list(POSITIONS)) for mode in ("overlay", "section")]
    return [np.asarray(picture.image).tobytes() for held in looked for picture in held.pictures]


def test_pictures_are_the_same_with_the_images_kept_or_dropped_and_drawn_again() -> None:
    with (
        mock.patch.object(workspace_module, "memory_share_bytes", return_value=0),
        slab_job(positions=POSITIONS) as job,
    ):
        dropped = drawn(job)
    with slab_job(positions=POSITIONS) as job:
        assert drawn(job) == dropped
        folder = Path(job.folder)
        renders = sorted((folder / KEPT_FILES.folder).glob("*.png"))
        job.close()
        with langslice.open_job(folder) as again:
            assert drawn(again) == dropped
        image = next(folder.parent.glob("*.png"))
        held = image.stat()
        os.utime(image, ns=(held.st_atime_ns, held.st_mtime_ns + 10**9))
        with langslice.open_job(folder) as touched:
            drawn(touched)
        assert renders
        assert len(list((folder / KEPT_FILES.folder).glob("*.png"))) > len(renders)
