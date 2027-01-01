"""Landmark pairs given as coordinates: a section end in its image file's pixels, an atlas end in
atlas micrometres, saved as the same pairs a picture gives, so ``landmark_triangulation``, the
fits that read saved pairs and the exports read them alike.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from langslice.core.geometry.affine import orientation_fractions
from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform
from langslice.job.atlas import Atlas
from tests.refusals import refused
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTION = next(iter(POSITIONS))
ENDS = [((100.0, 100.0), (112.0, 108.0)), ((200.0, 120.0), (212.0, 128.0))]
ENDS.append(((160.0, 150.0), (172.0, 158.0)))


def _annotation(section: Any) -> Image:
    """The annotation at the section's plane, on the plane's native pixels."""
    reach = section.reach
    return Atlas(reach.run, reach.records).reslice(section.slice_plane, "annotation")


def _coordinates(section: Any) -> list[dict[str, Any]]:
    """The section's saved pairs as coordinates, read through the library's own maps."""
    record = section.reach.records.get(section.id)
    width, height = section.fixed_size
    fractions = [pair.section_fraction_xy for pair in record.pairs]
    fixed_px = (
        AffineTransform(
            orientation_fractions(record.rotation_deg, flip=record.flip)
        ).transform_points(fractions)
        * np.array([width, height])
        - 0.5
    )
    file_px = section.transform_points(fixed_px, src="fixed", dst="file")
    native = np.array([pair.atlas_native_xy for pair in record.pairs])
    atlas_um = _annotation(section).index_to_physical(native)
    return [
        {"atlas": {"atlas_um": list(um)}, "section": {"file_px": list(px)}}
        for um, px in zip(atlas_um.tolist(), file_px.tolist(), strict=True)
    ]


def test_pairs_given_as_coordinates_are_the_pairs_a_picture_gives() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        picture = job.look(mode="overlay", sections=[SECTION]).pictures[0].number
        drawn = [
            {
                "atlas": {"picture": picture, "x": atlas[0], "y": atlas[1]},
                "section": {"picture": picture, "x": section[0], "y": section[1]},
            }
            for atlas, section in ENDS
        ]
        assert job.set_landmarks(section=SECTION, pairs=drawn, view=False).result.written
        section = job.section(SECTION)
        before = section.reach.records.get(section.id).pairs
        drawn_warp = job.landmark_triangulation(section=SECTION, view=False)
        assert drawn_warp.result.written, drawn_warp
        drawn_map = job.section(SECTION).native_xy()

        given = _coordinates(section)
        assert job.set_landmarks(section=SECTION, delete=["all"], view=False).result.written
        placed = job.set_landmarks(section=SECTION, pairs=given, view=False)
        assert placed.result.written, placed
        listed = placed.result.pairs[0]
        assert set(listed.section.to_json()) == {"file_px"}
        assert set(listed.atlas.to_json()) == {"atlas_um", "off_plane_um"}
        assert abs(listed.atlas.to_json()["off_plane_um"]) < 1e-6

        section = job.section(SECTION)
        after = section.reach.records.get(section.id).pairs
        for old, new in zip(before, after, strict=True):
            assert np.allclose(old.atlas_native_xy, new.atlas_native_xy, atol=1e-6)
            assert np.allclose(old.section_fraction_xy, new.section_fraction_xy, atol=1e-9)
            assert new.plane == old.plane
        given_warp = job.landmark_triangulation(section=SECTION, view=False)
        assert not given_warp.result.written, given_warp
        assert np.allclose(job.section(SECTION).native_xy(), drawn_map, atol=1e-4)


def test_a_coordinate_endpoint_it_cannot_read_or_off_the_atlas_is_refused() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        plane = _annotation(section)
        inside = plane.index_to_physical(np.array([150.0, 120.0])).tolist()
        off = plane.index_to_physical(np.array([2.0, 2.0])).tolist()
        for pair, words in (
            ({"atlas": {"file_px": [10, 10]}, "section": {"file_px": [10, 10]}}, "atlas_um"),
            ({"atlas": {"atlas_um": [1, 2]}, "section": {"file_px": [10, 10]}}, "3 finite"),
            ({"atlas": {"atlas_um": inside}, "section": {"file_px": [-5, 10]}}, "below 0"),
            ({"atlas": {"atlas_um": off}, "section": {"file_px": [10, 10]}}, "nearest point"),
        ):
            with refused(words):
                job.set_landmarks(section=SECTION, pairs=[pair], view=False)
        assert not job.section(SECTION).reach.records.get(SECTION).pairs
