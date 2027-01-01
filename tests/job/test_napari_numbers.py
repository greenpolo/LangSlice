"""The napari export's label numbering and pyramid halving are what they are defined to be; its
label image, drawn tile by tile without the section's coordinates, holds the maps' labels and
the hemispheres the coordinates give, on sections placed, flipped, turned and warped, on a
symmetric atlas and on one whose hemispheres are not; and sections written at once are the
sections written one at a time."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import zarr

from langslice.core.atlas.atlas import BrainAtlas
from langslice.core.atlas.planes import left_of_voxels
from langslice.job.exports import maps as maps_module
from langslice.job.exports.napari import _halved_image, region_values
from tests.allen_slab import AllenSlab
from tests.slab_job import POSITIONS, place_affine, slab_job

ORIENTATION = {
    "s0.png": {"flip": True, "rotation_deg": 0},
    "s1.png": {"flip": False, "rotation_deg": 90},
    "s2.png": {"flip": True, "rotation_deg": 270},
}
IDS = np.array([0, 3, 8, 997, 65535, 12345, 614454277, 4294967295], dtype=np.uint32)


@pytest.mark.parametrize(
    "regions",
    [
        np.random.default_rng(0).choice(IDS[:4], size=(40, 55)).astype(np.uint32),
        np.random.default_rng(1).choice(IDS, size=(40, 55)).astype(np.uint32),
        np.random.default_rng(2)
        .permutation(np.arange(1, 70_001, dtype=np.uint32))
        .reshape(350, 200),
    ],
    ids=["few", "wide-ids", "past-65535"],
)
def test_the_label_values_number_each_region_and_side_present_in_the_order_of_the_ids(
    regions: np.ndarray,
) -> None:
    left = np.random.default_rng(3).random(regions.shape) < 0.5
    pairs = list(zip(regions.ravel().tolist(), (~left).ravel().astype(int).tolist(), strict=True))
    keys = sorted({pair for pair in pairs if pair[0] > 0})
    number = {key: place for place, key in enumerate(keys, start=1)}
    numbered = region_values(regions, left)
    assert numbered.values.ravel().tolist() == [number.get(pair, 0) for pair in pairs]
    assert numbered.ids.tolist() == [region for region, _side in keys]
    assert numbered.left.tolist() == [side == 0 for _region, side in keys]
    assert numbered.values.dtype == (np.uint16 if len(keys) < 65536 else np.uint32)


@pytest.mark.parametrize("name", ["uint8", "uint16", "int16", "int8", "int32", "float32"])
def test_a_level_is_the_mean_of_each_2x2_block_rounded_half_to_even_for_whole_numbers(
    name: str,
) -> None:
    dtype, generator, shape = np.dtype(name), np.random.default_rng(1), (3, 31, 33)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        spread = generator.integers(info.min, int(info.max) + 1, size=shape).astype(dtype)
        planes = [spread, np.full(shape, info.max, dtype), np.full(shape, info.min, dtype)]
    else:
        planes = [(generator.standard_normal(shape) * 1000).astype(dtype)]
    for channels in planes:
        blocks = channels[:, :30, :32].reshape(3, 15, 2, 16, 2).mean(axis=(2, 4), dtype=np.float64)
        means = np.rint(blocks) if np.issubdtype(dtype, np.integer) else blocks
        halved = _halved_image(channels)
        assert halved.dtype == channels.dtype and np.array_equal(halved, means.astype(dtype))


def test_sections_written_at_once_are_the_sections_written_one_at_a_time() -> None:
    written: list[dict[str, bytes]] = []
    with slab_job(positions=POSITIONS) as job:
        for cores in ("1", "8"):
            with mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": cores}):
                folder = Path(job.export("napari").path)
            files = sorted(path for path in folder.rglob("*") if path.is_file())
            written.append({str(path.relative_to(folder)): path.read_bytes() for path in files})
    assert len(written[0]) > len(POSITIONS) and written[1] == written[0]


def AsymmetricSlab() -> BrainAtlas:
    """The slab marked asymmetric, its hemispheres volume split well off the middle."""
    slab = AllenSlab()
    hemispheres = np.ones(slab.annotation.shape, dtype=np.uint8)
    hemispheres[..., slab.annotation.shape[2] // 2 + 40 :] = 2
    facts = slab.facts.model_copy(update={"symmetric": False})
    volumes = {"template": slab.template, "annotation": slab.annotation}
    return BrainAtlas.from_arrays(facts, {**volumes, "hemispheres": hemispheres})


@pytest.mark.parametrize("stand_in", [AllenSlab, AsymmetricSlab])
def test_the_label_image_is_the_maps_labels_and_hemispheres(
    stand_in: Callable[[], BrainAtlas], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(maps_module, "MAP_TILES", maps_module.MapTiles(pixels=2048, columns=64))
    atlas = stand_in()
    with slab_job(atlas, positions=POSITIONS, orientation=ORIENTATION) as job:
        place_affine(job, list(POSITIONS))
        section = job.section("s1.png")
        bent = section.native_xy()
        bent[..., 0] += 1.5 * np.sin(np.linspace(0, np.pi, bent.shape[1]))[None, :]
        assert job.write([section.deformation_from(bent)]).ok
        folder = Path(job.export("napari").path)
        for name in POSITIONS:
            assert len(maps_module.tile_boxes(*job.section(name).file_size)) > 4
            store = zarr.open_group(str(folder / f"{Path(name).stem}.ome.zarr"), mode="r")
            values = np.asarray(store["labels/regions/0"])[0]
            facts = store["labels/regions"].attrs["image-label"]["properties"]
            ids = np.zeros(len(facts) + 1, np.int64)
            left = np.zeros(len(facts) + 1, bool)
            for item in facts:
                ids[item["label-value"]] = item["id"]
                left[item["label-value"]] = item["hemisphere"] == "Left"
            maps = job.section_maps(name, full_resolution=True)
            assert np.array_equal(ids[values], maps.labels)
            inside = maps.labels > 0
            voxels = maps.coords[inside].astype(np.float64) / np.asarray(atlas.resolution)
            assert inside.any()
            assert np.array_equal(left[values][inside], left_of_voxels(atlas, voxels.T))
