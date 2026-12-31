"""The engines on real tissue: six Nissl plates of the Allen Reference Atlas, scored against
Allen's own linear alignment of each plate to CCFv3 (``tests/allen_plates``). A plate is not the
atlas's average, so the distances are what the engines reach with room to spare; a wrong sign,
axis, unit or plane leaves them far behind. A bend has no answer here, so no warp is scored."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from langslice.core.atlas.planes import SlicePlane
from tests.allen_plates import allen_job, allen_positions, error_um, plates
from tests.registration_calls import elastix

pytestmark = pytest.mark.slow

PLATES = plates()
ALLEN_ANGLES = {"pitch": PLATES[0].pitch_deg, "yaw": PLATES[0].yaw_deg}
AWAY_MM = 0.4


@dataclass(frozen=True)
class Reached:
    """How near Allen's alignment the engines come on these plates."""

    worst_plate_um: float = 400.0
    middle_plate_um: float = 190.0


@pytest.fixture(scope="module")
def job() -> Iterator[Any]:
    """The six plates at Allen's positions and cutting angles."""
    with allen_job(positions=allen_positions(), angles=ALLEN_ANGLES) as made:
        yield made


def medians(job: Any, registrations: Any) -> list[float]:
    """Each plate's median distance from Allen's alignment under *registrations*, in um."""
    assert not registrations.failed, registrations.failed
    by_section = {registration.id: registration for registration in registrations}
    assert sorted(by_section) == sorted(plate.name for plate in PLATES)
    return [error_um(job, plate, by_section[plate.name])["median_um"] for plate in PLATES]


def test_an_affine_fit_from_allens_plane_lands_near_allens_alignment(job: Any) -> None:
    found = medians(job, elastix(list(job.sections), equalize=True))
    assert max(found) < Reached().worst_plate_um
    assert float(np.median(found)) < Reached().middle_plate_um


def test_a_plate_fits_its_own_plane_better_than_planes_away(job: Any) -> None:
    for plate in PLATES:
        section = job.section(plate.name)
        angles = section.slice_plane.angles
        away = (-AWAY_MM, 0.0, AWAY_MM)
        planes = [SlicePlane(plate.position_mm + offset, *angles) for offset in away]
        made = [elastix(section, at=plane, equalize=True) for plane in planes]
        assert all(len(one) == 1 and not one.failed for one in made), made
        before, own, after = (error_um(job, plate, one[0])["median_um"] for one in made)
        assert own < before and own < after, (plate.name, before, own, after)
