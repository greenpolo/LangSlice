"""The region outlines of a plane are traced once and kept for the atlas object.

A section is looked at again far more often than it is moved to another plane,
so the outlines of the planes drawn lately are kept, read-only: asked again
they are the arrays traced the first time, and another plane, depth or atlas
has outlines of its own.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from langslice.core.atlas.borders import region_outlines
from tests.allen_slab import AllenSlab

DEPTH = 5
POSITION_MM = 1.0


def same_values(one: list[np.ndarray], other: list[np.ndarray]) -> bool:
    """Tell whether two sets of outlines hold the same points."""
    return len(one) == len(other) and all(
        np.array_equal(a, b) for a, b in zip(one, other, strict=True)
    )


def same_arrays(one: list[np.ndarray], other: list[np.ndarray]) -> bool:
    """Tell whether two sets of outlines are the very same arrays."""
    return len(one) == len(other) and all(a is b for a, b in zip(one, other, strict=True))


def unkept_slab() -> Any:
    """The slab as an object that cannot be weakly referenced, which the planes do not take."""
    slab = AllenSlab()
    return SimpleNamespace(
        atlas_name=slab.atlas_name,
        orientation=slab.orientation,
        resolution=slab.resolution,
        metadata=slab.metadata,
        template=slab.template,
        reference=slab.reference,
        annotation=slab.annotation,
        structures=slab.structures,
    )


def test_a_plane_asked_again_gives_the_outlines_traced_the_first_time() -> None:
    atlas = AllenSlab()
    first = region_outlines(atlas, POSITION_MM, depth=DEPTH)
    again = region_outlines(atlas, POSITION_MM, depth=DEPTH)
    assert first
    assert same_arrays(first, again)
    assert first is not again


def test_kept_outlines_are_the_outlines_another_atlas_object_traces() -> None:
    atlas = AllenSlab()
    region_outlines(atlas, POSITION_MM, depth=DEPTH, pitch_deg=2.0, yaw_deg=-1.0)
    kept = region_outlines(atlas, POSITION_MM, depth=DEPTH, pitch_deg=2.0, yaw_deg=-1.0)
    afresh = region_outlines(AllenSlab(), POSITION_MM, depth=DEPTH, pitch_deg=2.0, yaw_deg=-1.0)
    assert same_values(kept, afresh)
    assert not same_arrays(kept, afresh)


def test_kept_outlines_cannot_be_written_to() -> None:
    outline = region_outlines(AllenSlab(), POSITION_MM, depth=DEPTH)[0]
    with pytest.raises(ValueError, match="read-only"):
        outline[0, 0] = 0.0


@pytest.mark.parametrize(
    "other",
    [
        {"position_mm": 1.2},
        {"depth": 3},
        {"pitch_deg": 3.0},
        {"yaw_deg": 3.0},
        {"plane": "horizontal", "position_mm": 2.0},
        {"smooth_window": 3},
        {"min_area_px": 200.0},
    ],
)
def test_another_plane_depth_or_tracing_has_outlines_of_its_own(other: dict[str, Any]) -> None:
    atlas = AllenSlab()
    asked: dict[str, Any] = {"position_mm": POSITION_MM, "depth": DEPTH}
    here = region_outlines(atlas, asked.pop("position_mm"), **asked)
    asked = {"position_mm": POSITION_MM, "depth": DEPTH, **other}
    position_mm = asked.pop("position_mm")
    there = region_outlines(atlas, position_mm, **asked)
    assert not same_values(here, there)
    assert same_values(there, region_outlines(AllenSlab(), position_mm, **asked))
    assert same_arrays(here, region_outlines(atlas, POSITION_MM, depth=DEPTH))


def test_a_depth_that_is_no_whole_number_is_refused_though_its_plane_is_kept() -> None:
    atlas = AllenSlab()
    region_outlines(atlas, POSITION_MM, depth=1)
    with pytest.raises(ValueError, match="depth must be a whole number"):
        region_outlines(atlas, POSITION_MM, depth=True)


def test_an_atlas_the_planes_do_not_take_is_refused_as_it_was() -> None:
    with pytest.raises(TypeError, match="weak reference"):
        region_outlines(unkept_slab(), POSITION_MM, depth=DEPTH)
