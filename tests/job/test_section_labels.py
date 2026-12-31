"""A section's labels without its coordinates (``section_labels``) are its maps' labels and the
hemispheres the whole section's coordinates give, on a grid of many tiles, on sections stored as
they are, flipped and turned."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from langslice.core.atlas.atlas import BrainAtlas
from langslice.core.atlas.planes import left_of_voxels
from langslice.core.maps.section_maps import section_frame
from langslice.job.exports import maps as maps_module
from langslice.job.exports.placed import placed
from tests.allen_slab import AllenSlab
from tests.slab_job import POSITIONS, opened_again, place_affine, slab_job

ORIENTATION = {
    "s0.png": {"flip": True, "rotation_deg": 0},
    "s1.png": {"flip": False, "rotation_deg": 90},
    "s2.png": {"flip": True, "rotation_deg": 270},
}


def AsymmetricSlab() -> BrainAtlas:
    """The slab marked asymmetric, its hemispheres volume split well off the middle."""
    slab = AllenSlab()
    hemispheres = np.ones(slab.annotation.shape, dtype=np.uint8)
    hemispheres[..., slab.annotation.shape[2] // 2 + 40 :] = 2
    facts = slab.facts.model_copy(update={"symmetric": False})
    volumes = {"template": slab.template, "annotation": slab.annotation}
    return BrainAtlas.from_arrays(facts, {**volumes, "hemispheres": hemispheres})


def _bend(job: Any, name: str) -> None:
    section = job.section(name)
    bent = section.native_xy().copy()
    bent[..., 0] += 1.5 * np.sin(np.linspace(0, np.pi, bent.shape[1]))[None, :]
    bent[..., 1] -= 0.7 * np.cos(np.linspace(0, np.pi, bent.shape[0]))[:, None]
    assert job.write([section.deformation_from(bent, digest=section.digest)]).ok


@pytest.mark.parametrize("stand_in", [AllenSlab, AsymmetricSlab])
def test_labels_are_the_maps_labels_and_hemispheres(
    stand_in: Callable[[], BrainAtlas], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(maps_module, "MAP_TILES", maps_module.MapTiles(pixels=2048, columns=64))
    atlas = stand_in()
    with slab_job(atlas, positions=POSITIONS, orientation=ORIENTATION) as job:
        place_affine(job, list(POSITIONS))
        _bend(job, "s1.png")
        opened = opened_again(job)
        export = placed(opened.job, opened.workspace)
        for name in POSITIONS:
            record = export.state.by_id(name)
            assert record is not None
            frame = section_frame(export.state, export.workspace, record)
            warp = export.warp(record)
            assert (warp is not None) == (name == "s1.png")
            assert len(maps_module.tile_boxes(*frame.working_size)) > 4
            maps = job.section_maps(name)
            labelled = maps_module.section_labels(export.workspace, frame, warp)
            assert np.array_equal(labelled.labels, maps.labels)
            inside = maps.labels > 0
            left = np.zeros(inside.shape, dtype=bool)
            voxels = maps.coords[inside].astype(np.float64) / np.asarray(atlas.resolution)
            left[inside] = left_of_voxels(atlas, voxels.T)
            assert inside.any() and np.array_equal(labelled.left, left)
