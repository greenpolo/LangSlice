"""Landmark triangulation composes onto a deformation a script wrote (dogfood F0031)."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.atlas.planes import SlicePlane
from langslice.core.geometry.placement import Placement
from langslice.core.geometry.transforms import AffineTransform
from tests.placing import adjusted
from tests.registration_calls import elastix_bspline
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"


def test_f0031_a_placement_rebuilt_to_round_off_is_the_same_placement() -> None:
    matrix = np.array([[0.9, 0.1, 3.0], [-0.1, 0.9, -2.0], [0.0, 0.0, 1.0]])
    plane = SlicePlane(5.62, 1.0, -0.5)
    stored = Placement("coronal", plane, AffineTransform(matrix))
    nudge = np.zeros((3, 3))
    nudge[:2] = 7e-15
    moved = SlicePlane(5.62 + 1e-14, 1.0, -0.5 - 1e-14)
    rebuilt = Placement("coronal", moved, AffineTransform(matrix + nudge))
    assert stored.same(rebuilt)
    assert not stored.same(
        Placement("coronal", plane, AffineTransform(matrix + 1e-3 * (nudge > 0)))
    )
    assert not stored.same(
        Placement("coronal", SlicePlane(5.63, 1.0, -0.5), stored.section_to_plane)
    )
    assert not stored.same(Placement("sagittal", plane, stored.section_to_plane))


@pytest.mark.slow
def test_f0031_landmarks_compose_onto_a_script_written_bspline() -> None:
    ends = [
        ((100.0, 100.0), (104.0, 102.0)),
        ((200.0, 120.0), (198.0, 123.0)),
        ((160.0, 150.0), (162.0, 154.0)),
    ]
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        written = job.write(elastix_bspline([job.section(SECTION)]))
        assert written.ok, written
        assert job.section(SECTION).deformation is not None
        picture = job.look(mode="overlay", sections=[SECTION])["pictures"][0]["id"]
        pairs = [
            {
                "atlas": {"picture": picture, "x": atlas[0], "y": atlas[1]},
                "section": {"picture": picture, "x": section[0], "y": section[1]},
            }
            for atlas, section in ends
        ]
        assert job.set_landmarks(section=SECTION, pairs=pairs, view=False)["status"] == "ok"
        reply = job.landmark_triangulation(section=SECTION)
        assert reply["status"] == "ok", reply


def test_a_section_write_refuses_a_non_finite_number_and_writes_nothing() -> None:
    import math

    from langslice.core.refusal import RefusalCode, RefusedError

    with slab_job(positions=POSITIONS) as job:
        held = job.section("s0.png").position_mm
        store = job.section("s0.png").reach.run.job
        with pytest.raises(RefusedError) as refused:
            store.set_section("s0.png", position_mm=math.nan)
        assert refused.value.code == RefusalCode.BAD_ARGUMENT
        for numpy_nan in (np.float32(math.nan), np.array([math.nan])):
            with pytest.raises(RefusedError) as numpy_refused:
                store.set_section("s0.png", position_mm=numpy_nan)
            assert numpy_refused.value.code == RefusalCode.BAD_ARGUMENT
        assert job.section("s0.png").position_mm == held
        assert store.set_section("s0.png", position_mm=held + 0.1)
        assert job.section("s0.png").position_mm == pytest.approx(held + 0.1)


def test_a_section_s_stored_records_are_its_own_copies() -> None:
    with slab_job(positions=POSITIONS) as job:
        assert job.write([adjusted(job.section("s0.png"), rotate_deg=1.0)]).ok
        placed = job.section("s0.png")
        assert job.write([placed.deformation_from(placed.native_xy(), digest=placed.digest)]).ok
        seen = job.section("s0.png").deformation
        assert seen is not None and isinstance(seen.steps[-1], dict)
        seen.steps[-1]["method"] = "changed by a script"
        again = job.section("s0.png").deformation
        assert again is not None and again.steps[-1].get("method") != "changed by a script"
