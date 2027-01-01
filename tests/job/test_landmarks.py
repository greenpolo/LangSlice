"""Landmark pairs: given on a picture or as coordinates (a section end in its image file's pixels,
an atlas end in atlas micrometres) they are the same pairs and the same warp; an endpoint that
cannot be read or lands outside is refused with where it lands; a non-finite number is never
written."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from tests.refusals import refused
from tests.slab_job import POSITIONS, TRUE_PLACEMENT, place_affine, slab_job

SECTION = next(iter(POSITIONS))
ENDS = ((100, 100, 112, 108), (200, 120, 212, 128), (160, 150, 172, 158))


def on_picture(job: Any, ends: Sequence[Sequence[int]] = ENDS) -> list[dict[str, Any]]:
    """*ends* (atlas x and y, then section x and y) as pairs on an overlay of the section."""
    picture = job.look(mode="overlay", sections=[SECTION]).pictures[0].number
    return [
        {
            "atlas": {"picture": picture, "x": ax, "y": ay},
            "section": {"picture": picture, "x": sx, "y": sy},
        }
        for ax, ay, sx, sy in ends
    ]


def as_coordinates(job: Any, pairs: Sequence[Any]) -> list[dict[str, dict[str, list[float]]]]:
    """Saved *pairs* given again as a file pixel and an atlas point."""
    section = job.section(SECTION)
    plane = job.atlas.reslice(section.slice_plane, "annotation")
    fractions = np.array([pair.section_fraction_xy for pair in pairs])
    file_px = fractions * np.array(section.file_size) - 0.5
    atlas_um = plane.index_to_physical(np.array([pair.atlas_native_xy for pair in pairs]))
    return [
        {"atlas": {"atlas_um": um}, "section": {"file_px": px}}
        for um, px in zip(atlas_um.tolist(), file_px.tolist(), strict=True)
    ]


def test_pairs_given_as_coordinates_are_the_pairs_a_picture_gives() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        drawn = job.set_landmarks(section=SECTION, pairs=on_picture(job), view=False).result
        assert drawn.written
        assert job.landmark_triangulation(section=SECTION, view=False).result.written
        drawn_map = job.section(SECTION).native_xy()
        given = as_coordinates(job, drawn.pairs)
        assert job.set_landmarks(section=SECTION, delete=["all"], view=False).result.written
        typed = job.set_landmarks(section=SECTION, pairs=given, view=False).result
        assert typed.written
        atlas_end = typed.pairs[0].atlas.to_json()
        assert set(typed.pairs[0].section.to_json()) == {"file_px"}
        assert set(atlas_end) == {"atlas_um", "off_plane_um"}
        assert abs(atlas_end["off_plane_um"]) < 1e-6
        for old, new in zip(drawn.pairs, typed.pairs, strict=True):
            assert np.allclose(old.atlas_native_xy, new.atlas_native_xy, atol=1e-6)
            assert np.allclose(old.section_fraction_xy, new.section_fraction_xy, atol=1e-9)
            assert new.plane == old.plane
        assert not job.landmark_triangulation(section=SECTION, view=False).result.written
        assert np.allclose(job.section(SECTION).native_xy(), drawn_map, atol=1e-4)


def test_an_endpoint_unread_or_outside_is_refused_saying_where_it_lands() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        plane = job.atlas.reslice(job.section(SECTION).slice_plane, "annotation")
        inside = plane.index_to_physical(np.array([150.0, 120.0])).tolist()
        off = plane.index_to_physical(np.array([2.0, 2.0])).tolist()
        file_px = {"file_px": [10, 10]}
        for pair, words in (
            ({"atlas": file_px, "section": file_px}, "atlas_um"),
            ({"atlas": {"atlas_um": [1, 2]}, "section": file_px}, "3 finite"),
            ({"atlas": {"atlas_um": inside}, "section": {"file_px": [-5, 10]}}, "below 0"),
            ({"atlas": {"atlas_um": off}, "section": file_px}, "nearest point"),
            (on_picture(job, [(100, 100, 2, 2)])[0], r"on the section at \(.*\) in fractions.*x -"),
        ):
            with refused(words):
                job.set_landmarks(section=SECTION, pairs=[pair], view=False)
        assert not job.set_landmarks(section=SECTION, view=False).result.pairs


def test_a_non_finite_number_is_refused_and_nothing_is_written() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        for made in (
            lambda: section.placed_at(math.nan),
            lambda: section.placed_at(np.float32(math.nan)),
            lambda: section.transform_from(TRUE_PLACEMENT * math.nan),
            lambda: job.write([section.placed_at(0.7)], angles=(math.nan, 0.0)),
        ):
            with refused("finite"):
                made()
        held = job.section(SECTION)
        assert held.position_mm == POSITIONS[SECTION] and held.affine is None
