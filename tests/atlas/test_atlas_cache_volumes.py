"""Atlas volumes in the disk cache: an atlas of any size is kept, a volume is built into its
file with the values of the whole-volume expression, and the volumes sampled from hold the atlas's
own values.

The atlases here are stand-ins with BrainGlobe's attributes, small enough to write whole.
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from scipy import ndimage

from langslice.core.atlas import disk_cache, load
from langslice.core.atlas.disk_cache import (
    ENV,
    Allocate,
    atlas_folder,
    built_volume,
    cached_volume,
    slabs,
    unique_values,
)
from langslice.core.atlas.images import (
    AUGMENTED_AP_OFFSET_MM,
    AUGMENTED_ATLAS,
    AUGMENTED_VOXEL_MM,
    BORROWED_NISSL,
    atlas_volume,
    image_peak,
)
from langslice.core.atlas.planes import AtlasPlanes

SHAPE = (9, 5, 4)
CCF_SHAPE = (66, 40, 57)
CCF_UM = 200.0


class Toy:
    """A stand-in atlas named *name*: a ramp for a template and five region ids."""

    orientation = "asr"

    def __init__(self, name: str, shape: tuple[int, ...] = SHAPE, um: float = 100.0) -> None:
        count = int(np.prod(shape))
        values = np.random.default_rng(7).integers(0, 5, count)
        ids = np.array([0, 8, 997, 484682516, 614454277], dtype=np.uint32)
        self.atlas_name = name
        self.resolution = (um, um, um)
        self.shape = shape
        self.metadata = {"version": "1.0"}
        self.template: np.ndarray = (np.arange(count, dtype=np.uint16) * 37 % 1000).reshape(shape)
        self.annotation: np.ndarray = ids[values].reshape(shape)
        self.additional_references: dict[str, np.ndarray] = {}


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The atlas cache switched on in a folder of the test."""
    folder = tmp_path / "atlas-cache"
    monkeypatch.setenv(ENV, str(folder))
    return folder


@pytest.fixture
def one_plane_slabs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every volume read and written a plane at a time."""
    monkeypatch.setattr(disk_cache, "SLAB_BYTES", 1)


def ramp(allocate: Allocate) -> np.ndarray:
    out = allocate(SHAPE, np.float32)
    out[...] = np.arange(180, dtype=np.float32).reshape(SHAPE)
    return out


def test_a_volume_is_built_into_its_file_and_read_from_it_afterwards(cache: Path) -> None:
    atlas = Toy("built_into_its_file")
    asked: list[Any] = []

    def build(allocate: Allocate) -> np.ndarray:
        out = ramp(allocate)
        asked.append(type(out))
        return out

    first = built_volume(atlas, "ramp", build)
    again = built_volume(atlas, "ramp", build)

    assert asked == [np.memmap]
    assert isinstance(first, np.memmap) and isinstance(again, np.memmap)
    assert not first.flags.writeable
    assert np.array_equal(first, np.arange(180, dtype=np.float32).reshape(SHAPE))
    folder = atlas_folder(atlas)
    assert folder is not None
    assert sorted(path.name for path in folder.iterdir()) == ["ramp.npy"]
    saved = io.BytesIO()
    np.save(saved, ramp(np.empty))
    assert (folder / "ramp.npy").read_bytes() == saved.getvalue()


def test_with_the_cache_off_a_volume_is_built_in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "off")
    volume = built_volume(Toy("built_in_memory"), "ramp", ramp)

    assert not isinstance(volume, np.memmap)
    assert np.array_equal(volume, np.arange(180, dtype=np.float32).reshape(SHAPE))


def test_an_atlas_of_any_size_is_kept(cache: Path) -> None:
    atlas = Toy("ten_micrometre_mouse")
    atlas.shape = (1320, 800, 1140)

    kept = cached_volume(atlas, "facts", lambda: np.arange(6))

    assert isinstance(kept, np.memmap)
    assert np.array_equal(kept, np.arange(6))


def test_the_values_of_a_volume_are_numpys_over_its_slabs(one_plane_slabs: None) -> None:
    annotation = Toy("unique_values").annotation

    assert [(rows.start, rows.stop) for rows in slabs(SHAPE, 4)] == [(k, k + 1) for k in range(9)]
    assert unique_values(annotation).dtype == annotation.dtype
    assert np.array_equal(unique_values(annotation), np.unique(annotation))


def test_a_plane_reads_the_atlas_own_values_and_its_kept_spline(cache: Path) -> None:
    atlas = Toy("sampled_volumes")
    flat = AtlasPlanes.at(atlas, "coronal", 0.3)
    tilted = AtlasPlanes.at(atlas, "coronal", 0.3, 4.0)

    assert np.array_equal(flat.sample("annotation"), atlas.annotation[3])
    assert np.array_equal(flat.sample("template", order=3), atlas.template[3].astype(np.float32))
    cubic = tilted.sample("template", order=3)
    folder = atlas_folder(atlas)
    assert folder is not None
    spline = np.load(folder / "template_spline3.npy")
    whole = np.asarray(atlas.template, dtype=np.float32)
    filtered = ndimage.spline_filter(whole, order=3, mode="constant", output=cast(Any, np.float32))
    assert np.array_equal(spline, filtered)
    coords = tilted.index_grid()
    expected = ndimage.map_coordinates(filtered, coords, order=3, mode="constant", prefilter=False)
    assert np.array_equal(cubic, expected)


def test_the_brightest_voxel_of_an_image_is_measured_once_and_kept(cache: Path) -> None:
    measured = Toy("brightest_voxel")
    later = Toy("brightest_voxel")
    later.template = np.zeros(SHAPE, np.float32)

    assert image_peak(measured, "template") == float(measured.template.max()) == 999.0
    assert image_peak(later, "template") == 999.0


def test_the_borrowed_nissl_holds_the_whole_volume_values(
    cache: Path, one_plane_slabs: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    atlas = Toy("borrows_a_nissl", CCF_SHAPE, CCF_UM)
    source = np.random.default_rng(3).integers(0, 4000, (96, 80, 120)).astype(np.uint16)
    augmented = SimpleNamespace(template=source)
    monkeypatch.setattr(load, "load_atlas", lambda name: {AUGMENTED_ATLAS: augmented}[name])

    nissl = atlas_volume(atlas, BORROWED_NISSL)

    step = np.full(3, CCF_UM / 1000.0 / AUGMENTED_VOXEL_MM)
    offset = 0.5 * step - 0.5 + np.array([AUGMENTED_AP_OFFSET_MM / AUGMENTED_VOXEL_MM, 0, 0])
    whole = ndimage.affine_transform(
        source,
        np.diag(step),
        offset=cast(Any, offset),
        output_shape=CCF_SHAPE,
        order=1,
        output=np.uint16,
    )
    whole[atlas.annotation == 0] = 0
    assert isinstance(nissl, np.memmap) and nissl.dtype == np.uint16
    assert int(np.count_nonzero(nissl)) > 0
    assert np.array_equal(nissl, whole)
