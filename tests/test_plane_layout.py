"""How each cutting plane lies in a picture.

A coronal and a horizontal plane are shown with the atlas midline down the
picture, the hemispheres left and right of it; a sagittal plane lies with the
anterior-posterior axis across. Every reader of the layout agrees with the
one rule (``shown_transposed``), and a horizontal job written in the older
layout is refused.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from langslice.core.atlas.load import orient_slice_for_display
from langslice.core.geometry.oblique import (
    plane_axes,
    plane_index_affine,
    plane_index_coordinates,
)
from langslice.core.space import PLANES, Plane, atlas_space_context, shown_transposed
from langslice.job.state_file import STATE_FORMAT_VERSION, checkpoint_of

SHAPE = (20, 12, 16)
ACROSS = {"coronal": "ml", "horizontal": "ml", "sagittal": "ap"}
DOWN = {"coronal": "dv", "horizontal": "ap", "sagittal": "dv"}


def atlas() -> Any:
    volume = np.zeros(SHAPE, dtype=np.uint8)
    return SimpleNamespace(
        atlas_name="layout",
        orientation="asr",
        template=volume,
        annotation=volume,
        resolution=(25.0, 25.0, 25.0),
    )


def axis_named(name: str) -> int:
    context = atlas_space_context(atlas())
    return {
        "ap": context.ap_axis_index,
        "dv": context.dv_axis_index,
        "ml": context.ml_axis_index,
    }[name]


@pytest.mark.parametrize("plane", PLANES)
def test_each_plane_lies_as_its_pictures_say(plane: Plane) -> None:
    coords = plane_index_coordinates(atlas(), 0.1, plane)
    across, down = axis_named(ACROSS[plane]), axis_named(DOWN[plane])
    assert coords.shape[1:] == (SHAPE[down], SHAPE[across])
    assert np.allclose(np.diff(coords[across], axis=1), 1.0)
    assert np.allclose(np.diff(coords[down], axis=0), 1.0)
    assert np.allclose(np.diff(coords[across], axis=0), 0.0)


def test_the_midline_runs_down_a_coronal_and_a_horizontal_picture() -> None:
    midline = axis_named("ml")
    for plane in ("coronal", "horizontal"):
        coords = plane_index_coordinates(atlas(), 0.1, plane)
        assert np.ptp(coords[midline], axis=0).max() == 0.0, plane
    assert shown_transposed("sagittal")
    assert not shown_transposed("coronal")
    assert not shown_transposed("horizontal")


def test_a_horizontal_picture_has_the_nose_up() -> None:
    coords = plane_index_coordinates(atlas(), 0.1, "horizontal")
    ap = coords[axis_named("ap")]
    assert ap[0, 0] < ap[-1, 0]


@pytest.mark.parametrize("plane", PLANES)
def test_every_reader_of_the_layout_agrees(plane: Plane) -> None:
    held = atlas()
    coords = plane_index_coordinates(held, 0.1, plane)
    index = plane_index_affine(held, 0.1, plane)
    rows, cols = coords.shape[1:]
    for row, col in ((0, 0), (rows - 1, 0), (0, cols - 1), (rows - 1, cols - 1)):
        assert np.allclose(index @ np.array([row, col, 1.0]), coords[:, row, col])
    normal = plane_axes(held, plane)[0]
    flat = np.take(np.arange(np.prod(SHAPE)).reshape(SHAPE), 4, axis=normal)
    assert orient_slice_for_display(flat, plane).shape == (rows, cols)


def test_a_horizontal_job_in_the_older_layout_is_refused() -> None:
    older = {"format_version": STATE_FORMAT_VERSION - 1, "slices": []}
    with pytest.raises(ValueError, match="midline down the picture"):
        checkpoint_of({**older, "plane": "horizontal"})
    for plane in ("coronal", "sagittal"):
        assert checkpoint_of({**older, "plane": plane}).fields["plane"] == plane
    assert (
        checkpoint_of(
            {"format_version": STATE_FORMAT_VERSION, "plane": "horizontal", "slices": []}
        ).fields["plane"]
        == "horizontal"
    )
