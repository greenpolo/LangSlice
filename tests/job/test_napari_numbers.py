"""The napari export's numbering and halving are what they are defined to be, and sections
written at once are the sections written one at a time."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from langslice.job.exports.napari import _halved_image, region_values
from tests.slab_job import POSITIONS, slab_job

SIDE_ID_CHOICES = np.array([0, 3, 8, 997, 65535, 12345, 614454277, 4294967295], dtype=np.uint32)


def numbered_by_definition(
    regions: np.ndarray, left: np.ndarray
) -> tuple[np.ndarray, list[int], list[bool]]:
    """Each (id, side) present from 1 in the order of the ids, left before right; 0 for no id."""
    keys = sorted(
        {
            (int(region), 0 if on_left else 1)
            for region, on_left in zip(regions.ravel(), left.ravel(), strict=True)
            if region > 0
        }
    )
    number = {key: place for place, key in enumerate(keys, start=1)}
    values = [
        number.get((int(region), 0 if on_left else 1), 0)
        for region, on_left in zip(regions.ravel(), left.ravel(), strict=True)
    ]
    return (
        np.array(values).reshape(regions.shape),
        [region for region, _side in keys],
        [side == 0 for _region, side in keys],
    )


@pytest.mark.parametrize("seed", range(6))
def test_the_label_values_number_each_region_and_side_present_in_the_order_of_the_ids(
    seed: int,
) -> None:
    """A pixel's value is the place of its (atlas id, side) among those present, the ids
    ascending and left before right, 0 outside the atlas, whichever ids are present."""
    generator = np.random.default_rng(seed)
    shape = (40, 55)
    regions = generator.choice(SIDE_ID_CHOICES[: 3 + seed], size=shape).astype(np.uint32)
    left = generator.random(shape) < 0.5
    numbered = region_values(regions, left)
    values, ids, on_left = numbered_by_definition(regions, left)
    assert np.array_equal(numbered.values, values)
    assert numbered.ids.tolist() == ids
    assert numbered.left.tolist() == on_left
    assert numbered.values.dtype == np.uint16


def test_more_than_65535_places_are_numbered_in_32_bits() -> None:
    """The values widen to ``uint32`` once the (id, side) places pass what 16 bits hold, whether
    or not the last place is present."""
    generator = np.random.default_rng(0)
    regions = generator.permutation(np.arange(1, 70_001, dtype=np.uint32)).reshape(350, 200)
    left = generator.random(regions.shape) < 0.5
    numbered = region_values(regions, left)
    values, ids, on_left = numbered_by_definition(regions, left)
    assert numbered.values.dtype == np.uint32
    assert np.array_equal(numbered.values, values)
    assert numbered.ids.tolist() == ids
    assert numbered.left.tolist() == on_left


@pytest.mark.parametrize("name", ["uint8", "uint16", "int16", "int8", "int32", "float32"])
def test_a_level_is_the_mean_of_each_2x2_block_rounded_half_to_even_for_whole_numbers(
    name: str,
) -> None:
    """Whole-number samples of any width come out as numpy's float mean of each block, rounded
    half to even (the sum of four is often an odd number of quarters), at the extremes of the
    sample type too."""
    dtype = np.dtype(name)
    generator = np.random.default_rng(1)
    shape = (3, 31, 33)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        spread = generator.integers(info.min, int(info.max) + 1, size=shape).astype(dtype)
        small = generator.integers(max(info.min, -9), 10, size=shape).astype(dtype)
        planes = [spread, small, np.full(shape, info.max, dtype), np.full(shape, info.min, dtype)]
    else:
        planes = [(generator.standard_normal(shape) * 1000).astype(dtype)]
    for channels in planes:
        rows, cols = shape[1] // 2, shape[2] // 2
        blocks = channels[:, : 2 * rows, : 2 * cols].reshape(len(channels), rows, 2, cols, 2)
        means = blocks.mean(axis=(2, 4), dtype=np.float64)
        if np.issubdtype(dtype, np.integer):
            means = np.rint(means)
        halved = _halved_image(channels)
        assert halved.dtype == channels.dtype
        assert np.array_equal(halved, means.astype(dtype))


def written_files(folder: Path) -> dict[str, bytes]:
    """Every file under *folder* by its path below it, with its bytes."""
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def test_sections_written_at_once_are_the_sections_written_one_at_a_time() -> None:
    """The same files, byte for byte, whether the export has one core to write its sections on
    or all of them."""
    with slab_job(positions=POSITIONS) as job:
        with mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "1"}):
            one_at_a_time = written_files(Path(job.export("napari").path))
        with mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "8"}):
            at_once = written_files(Path(job.export("napari").path))
    assert len(one_at_a_time) > len(POSITIONS)
    assert at_once == one_at_a_time
