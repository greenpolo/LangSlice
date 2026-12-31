"""The engines on real tissue: six Nissl plates of the Allen Reference Atlas.

The answer is Allen's own alignment of each plate to CCFv3
(``tests/allen_plates``), a linear one. A plate is a real brain that is not
the atlas's average, so no fit lands on Allen's alignment exactly: the
distances below are what the engines reach on the lab workstation with room
to spare, and a wrong sign, axis, unit or plane leaves them far behind. A
deformation is not scored here: a bend has no answer in a linear alignment.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.engines import stackfit
from tests.allen_plates import allen_job, allen_positions, error_um, plates
from tests.registration_calls import elastix, fireants_affine

pytestmark = pytest.mark.slow

PLATES = plates()
ALLEN_ANGLES = {"pitch": PLATES[0].pitch_deg, "yaw": PLATES[0].yaw_deg}
AWAY_MM = 0.4


@dataclass(frozen=True)
class Reached:
    """How near Allen's alignment the engines come on these plates."""

    worst_plate_um: float = 400.0
    middle_plate_um: float = 190.0
    depth_search_worst_mm: float = 0.85
    depth_search_middle_mm: float = 0.35
    plane_fit_depth_um: float = 220.0


REACHED = Reached()


@pytest.fixture(scope="module")
def job() -> Iterator[Any]:
    """The six plates at Allen's positions and cutting angles."""
    with allen_job(positions=allen_positions(), angles=ALLEN_ANGLES) as made:
        yield made


def medians(job: Any, registrations: Any) -> list[float]:
    """Each plate's median distance from Allen's alignment under its
    registration of *registrations*, micrometres."""
    assert not registrations.failed, registrations.failed
    by_section = {registration.id: registration for registration in registrations}
    assert sorted(by_section) == sorted(plate.name for plate in PLATES)
    return [error_um(job, plate, by_section[plate.name])["median_um"] for plate in PLATES]


@pytest.mark.parametrize("engine", [elastix, fireants_affine])
def test_an_affine_fit_from_allens_plane_lands_near_allens_alignment(job: Any, engine: Any) -> None:
    found = medians(job, engine(list(job.sections)))
    assert max(found) < REACHED.worst_plate_um
    assert float(np.median(found)) < REACHED.middle_plate_um


def test_a_plate_fits_its_own_plane_better_than_planes_away(job: Any) -> None:
    for plate in PLATES:
        section = job.section(plate.name)
        at = [plate.position_mm - AWAY_MM, plate.position_mm, plate.position_mm + AWAY_MM]
        made = elastix(section, at=at)
        assert not made.failed and len(made) == len(at), made
        before, own, after = (
            error_um(job, plate, registration)["median_um"] for registration in made
        )
        assert own < before and own < after, (plate.name, before, own, after)


def test_the_depth_search_finds_the_plates_from_the_opening_placement() -> None:
    with allen_job(angles=ALLEN_ANGLES) as opened:
        sections = sorted(opened.sections, key=lambda section: section.id)
        sampler = opened.atlas.sampler(images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0, device=sampler.device)
        found = stackfit.search_depths(
            sections, images, sampler, positions_mm=list(np.arange(1.0, 12.01, 0.2))
        )
        truth = [allen_positions()[section.id] for section in sections]
        off_mm = np.abs(np.asarray(found.positions_mm, dtype=np.float64) - truth)
        assert off_mm.max() < REACHED.depth_search_worst_mm
        assert float(np.median(off_mm)) < REACHED.depth_search_middle_mm
        assert list(found.positions_mm) == sorted(found.positions_mm)


def test_stalign_3d_keeps_a_plate_near_allens_plane(job: Any) -> None:
    written = job.write(elastix(list(job.sections)))
    assert written.ok, written
    made = engines.stalign_3d(list(job.sections), iterations=200)
    assert not made.failed, made.failed
    for registration in made:
        plate = next(plate for plate in PLATES if plate.name == registration.id)
        assert error_um(job, plate, registration)["depth_um"] < REACHED.plane_fit_depth_um
