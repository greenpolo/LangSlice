"""A section's labels without its coordinates (``section_labels``) are its maps' labels and the
hemispheres the whole section's coordinates give, on a grid of many tiles; and the grid moved
through a deformation column by column and row by row (``GridSampler``) is the grid moved
point by point, on sections stored as they are, flipped and turned."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.maps.section_maps import (
    GridSampler,
    section_frame,
    section_labels,
    section_maps,
    tile_boxes,
)
from langslice.job.exports.exporter import placed
from langslice.verbs.handle import opened_behind
from tests.allen_slab import AllenSlab
from tests.slab_job import POSITIONS, place_affine, slab_job

ORIENTATION = {
    "s0.png": {"flip": True, "rotation_deg": 0},
    "s1.png": {"flip": False, "rotation_deg": 90},
    "s2.png": {"flip": True, "rotation_deg": 270},
}


class AsymmetricSlab(AllenSlab):
    """The slab marked asymmetric, its hemispheres volume split well off the middle."""

    metadata = {"species": "Mus musculus", "symmetric": False}

    def __init__(self) -> None:
        super().__init__()
        ml = self.annotation.shape[2]
        self.hemispheres = np.ones(self.annotation.shape, dtype=np.uint8)
        self.hemispheres[..., ml // 2 + 40 :] = 2


def _bend(job: Any, name: str) -> None:
    section = job.section(name)
    bent = section.native_xy().copy()
    bent[..., 0] += 1.5 * np.sin(np.linspace(0, np.pi, bent.shape[1]))[None, :]
    bent[..., 1] -= 0.7 * np.cos(np.linspace(0, np.pi, bent.shape[0]))[:, None]
    assert job.write([section.deformation_from(bent, digest=section.digest)]).ok


@pytest.mark.parametrize("stand_in", [AllenSlab, AsymmetricSlab])
def test_labels_are_the_maps_labels_and_hemispheres(stand_in: type[AllenSlab]) -> None:
    atlas = stand_in()
    with slab_job(atlas, positions=POSITIONS, orientation=ORIENTATION) as job:
        place_affine(job, list(POSITIONS))
        _bend(job, "s1.png")
        opened = opened_behind(job)
        export = placed(opened.job, opened.ctx)
        hemispheres = AtlasPlanes.at(atlas, "coronal", 0.0)
        for name in POSITIONS:
            record = export.state.by_id(name)
            assert record is not None
            frame = section_frame(export.state, export.workspace, record)
            warp, _stored = export.warp(record)
            assert (warp is not None) == (name == "s1.png")
            size = (frame.working_size[0] * 6, frame.working_size[1] * 6)
            assert len(tile_boxes(*size)) > 4
            maps = section_maps(export.workspace, frame, warp, size=size, with_residual=False)
            labelled = section_labels(export.workspace, frame, warp, size=size)
            assert np.array_equal(labelled.labels, maps.labels)
            inside = maps.labels > 0
            left = np.zeros(inside.shape, dtype=bool)
            voxels = maps.coords[inside].astype(np.float64) / np.asarray(atlas.resolution)
            left[inside] = hemispheres.left_of_voxels(voxels.T)
            assert inside.any() and np.array_equal(labelled.left, left)


def test_the_grid_moves_through_a_deformation_as_point_by_point() -> None:
    with slab_job(positions=POSITIONS, orientation=ORIENTATION) as job:
        place_affine(job, list(POSITIONS))
        for name in POSITIONS:
            _bend(job, name)
        opened = opened_behind(job)
        export = placed(opened.job, opened.ctx)
        for name in POSITIONS:
            record = export.state.by_id(name)
            assert record is not None
            frame = section_frame(export.state, export.workspace, record)
            warp, _stored = export.warp(record)
            assert warp is not None
            width, height = frame.working_size
            sampler = GridSampler(frame, warp, (width, height))
            assert sampler.separable
            grid = frame.grid((width, height))
            to_native = frame.to_native(warp) @ AffineTransform(grid.affine)
            for r0, r1, c0, c1 in tile_boxes(width, height):
                expected = to_native.transform_points(grid.index_grid(r0, r1)[:, c0:c1])
                assert np.array_equal(sampler.native(r0, r1, c0, c1), expected)
