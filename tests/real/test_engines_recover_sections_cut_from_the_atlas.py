"""Every engine finds sections cut out of the real atlas.

Four coronal planes of ``allen_mouse_25um``, each turned, shifted, stretched
and bent by a known amount (``tests/real_brain``), are fitted against the
atlas image they were cut from. The answer is exact, so each engine is held
to a distance from it: about three times what it reaches on the lab
workstation, far below what a wrong sign, axis, unit or plane would leave.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from langslice import engines
from tests.real_brain import CUTS, POSITIONS, error_um, real_job
from tests.registration_calls import elastix, elastix_bspline, fireants, fireants_affine

pytestmark = pytest.mark.slow

SAME_IMAGE = "template"


@pytest.fixture(scope="module")
def job() -> Iterator[Any]:
    """The four cut sections at their true positions, the Elastix affine
    written: where each deformation engine starts."""
    with real_job(positions=POSITIONS) as made:
        written = made.write(elastix(list(made.sections), moving=SAME_IMAGE))
        assert written.ok and len(written.written) == len(CUTS), written
        yield made


def errors(job: Any, registrations: Any = ()) -> list[dict[str, float]]:
    """Each cut's distance from the truth, as the job holds it or as its
    registration of *registrations* would leave it."""
    assert not getattr(registrations, "failed", ()), registrations.failed
    by_section = {registration.id: registration for registration in registrations}
    assert not registrations or sorted(by_section) == sorted(POSITIONS)
    return [error_um(job, cut, by_section.get(cut.name)) for cut in CUTS]


def test_the_opening_placement_is_far_and_the_elastix_affine_is_near(job: Any) -> None:
    with real_job(positions=POSITIONS) as untouched:
        opening = errors(untouched)[:3]
    assert all(found["median_um"] > 100.0 for found in opening)
    assert all(found["median_um"] < 40.0 and found["depth_um"] < 1.0 for found in errors(job))


def test_elastix_bspline_recovers_the_bend(job: Any) -> None:
    found = errors(job, elastix_bspline(list(job.sections), moving=SAME_IMAGE))
    assert all(each["median_um"] < 6.0 and each["p95_um"] < 20.0 for each in found)


def test_fireants_recovers_the_bend(job: Any) -> None:
    found = errors(job, fireants(list(job.sections), coarse=False, moving=SAME_IMAGE))
    assert all(each["median_um"] < 12.0 and each["p95_um"] < 60.0 for each in found)


def test_the_fireants_affine_stays_on_the_sections(job: Any) -> None:
    found = errors(job, fireants_affine(list(job.sections), moving=SAME_IMAGE))
    assert all(each["median_um"] < 100.0 for each in found)


def test_stalign_recovers_the_bend(job: Any) -> None:
    found = errors(job, engines.stalign(list(job.sections), atlas_image=SAME_IMAGE))
    assert all(each["median_um"] < 20.0 and each["p95_um"] < 60.0 for each in found)


def test_stalign_plane_keeps_a_well_placed_section_on_its_plane(job: Any) -> None:
    made = engines.stalign_plane(list(job.sections), atlas_image=SAME_IMAGE)
    assert all(each["depth_um"] < 60.0 and each["median_um"] < 100.0 for each in errors(job, made))
    for registration in made:
        assert registration.at_position_mm == pytest.approx(POSITIONS[registration.id], abs=0.05)
        assert max(abs(angle) for angle in registration.at_angles) < 1.5


def test_stalign_3d_keeps_a_well_placed_section_on_its_plane(job: Any) -> None:
    made = engines.stalign_3d(list(job.sections), atlas_image=SAME_IMAGE, iterations=200)
    assert all(each["depth_um"] < 30.0 and each["median_um"] < 70.0 for each in errors(job, made))
    for registration in made:
        assert registration.at_position_mm == pytest.approx(POSITIONS[registration.id], abs=0.03)
        assert registration.meta["off_plane_um"]["median"] < 60.0


def test_emlddmm_stays_on_the_sections(job: Any) -> None:
    found = errors(job, engines.emlddmm(list(job.sections), 200.0, atlas_image=SAME_IMAGE))
    assert all(each["median_um"] < 80.0 for each in found)


def test_emlddmm_plane_finds_the_planes(job: Any) -> None:
    made = engines.emlddmm_plane(list(job.sections), 200.0, atlas_image=SAME_IMAGE)
    assert all(each["depth_um"] < 75.0 and each["median_um"] < 70.0 for each in errors(job, made))
    for registration in made:
        assert max(abs(angle) for angle in registration.at_angles) < 1.0


def test_spomialign_stays_on_the_sections(job: Any) -> None:
    found = errors(job, engines.spomialign(list(job.sections), atlas_image=SAME_IMAGE))
    assert all(each["median_um"] < 200.0 for each in found)
