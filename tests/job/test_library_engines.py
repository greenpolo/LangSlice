"""``langslice.engines``: the engines as library calls over several sections and
candidate planes, returning registrations that nothing writes until the script
chooses."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.atlas.planes import SlicePlane
from langslice.core.refusal import RefusedError
from langslice.job.registration import Registrations
from tests.allen_slab import plane_of
from tests.job.fit_truth import mean_error_px, tissue_pixels, true_native_map
from tests.registration_calls import elastix, fireants
from tests.slab_job import POSITIONS, fit_affine, place_affine, slab_job

SECTION = "s0.png"


def truth_and_tissue(job: Any) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Where each fixed image grid pixel of the slab job's sections really sits in the
    atlas, and per section the pixels well inside its tissue."""
    truth = true_native_map(job.section(SECTION).fixed_size)
    return truth, {
        name: tissue_pixels(truth, plane_of(position)) for name, position in POSITIONS.items()
    }


def affine_error(job: Any, name: str, truth: np.ndarray, inside: dict[str, np.ndarray]) -> float:
    """How far the section's written linear placement lies from the truth."""
    return mean_error_px(job.section(name).native_xy(), truth, inside[name])


@pytest.mark.slow
def test_elastix_at_another_plane_holds_it_and_writes_nothing() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        before = {name: job.section(name).affine for name in POSITIONS}
        held = [job.section(SECTION), job.section("s1.png")]
        own = elastix(held)
        assert [registration.at_position_mm for registration in own] == [None, None]
        there = SlicePlane(POSITIONS["s1.png"], 2.0, 0.0)
        moved = elastix(held, at={SECTION: there})
        assert isinstance(moved, Registrations) and len(moved) == 2
        by_id = {registration.id: registration for registration in moved}
        assert by_id[SECTION].at_position_mm == pytest.approx(there.position_mm)
        assert by_id[SECTION].at_angles == (2.0, 0.0)
        assert by_id["s1.png"].at_position_mm is None
        assert {name: job.section(name).affine for name in POSITIONS} == before


@pytest.mark.slow
def test_a_sections_own_mask_moves_its_fit() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        left = np.zeros((height, width), bool)
        left[:, : width // 2] = True
        mine = elastix(section, fixed_mask=left)
        plain = elastix(section)
        assert not np.allclose(mine[0].matrix, plain[0].matrix)
        assert job.write([mine[0]]).ok


@pytest.mark.slow
def test_fireants_gives_a_deformation_that_lands_nearer_the_true_placement() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        truth, inside = truth_and_tissue(job)
        linear = affine_error(job, SECTION, truth, inside)
        made = fireants(job.section(SECTION))
        assert len(made) == 1 and not made.failed
        assert made[0].deformation is not None and made[0].map.ndim == 3
        deformed = mean_error_px(made[0].map, truth, inside[SECTION])
        assert deformed < 0.65 * linear and deformed < 0.5


@pytest.mark.slow
def test_spomialign_gives_transforms_without_writing() -> None:
    from langslice.engines.spomialign_fit.matching import weights_missing

    if weights_missing():
        pytest.skip("SPOmiAlign's RoMa weights are not downloaded")
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        truth, inside = truth_and_tissue(job)
        before = job.section(SECTION).affine
        made = engines.spomialign([job.section(SECTION), job.section("s1.png")])
        assert len(made) + len(made.failed) == 2
        assert job.section(SECTION).affine == before
        assert all(registration.transform is not None for registration in made)
        for registration in made:
            assert mean_error_px(registration.map, truth, inside[registration.id]) < 1.5
        assert all(miss.refusal.message for miss in made.failed)
        with pytest.raises(RefusedError, match="both"):
            engines.spomialign(job.section(SECTION), fit="both")


@pytest.mark.slow
def test_elastix_fits_sections_together_in_its_workers_and_matches_one_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On sixteen cores a call's sections are fitted two at once, each in a worker process, and
    the transforms are the ones fitted in turn."""
    from langslice.engines import elastix as elastix_engine

    monkeypatch.setenv("LANGSLICE_CPU_CORES", "16")
    monkeypatch.setattr(elastix_engine, "free_memory_gib", lambda: 64.0)
    with slab_job(positions=POSITIONS) as job:
        sections = [job.section(name) for name in POSITIONS]
        method = elastix_engine.ElastixAffineRegistration()
        assert method.parallel_fits == 2
        together = engines.register(sections, method)
        monkeypatch.setattr(elastix_engine, "_parallel_fits", lambda: 1)
        apart = engines.register(sections, method)
        assert not together.failed and len(together) == len(sections)
        for alone, beside in zip(apart, together, strict=True):
            assert np.array_equal(alone.matrix, beside.matrix)


def test_a_deformation_made_at_a_new_plane_moves_the_section_in_the_same_write() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        moved_to = POSITIONS[SECTION] + 0.05
        bent = section.deformation_from(section.native_xy() + 0.5, position_mm=moved_to)
        assert bent.at_position_mm == bent.position_mm == pytest.approx(moved_to)
        written = job.write([bent])
        assert written.ok and written.rows[0]["status"] == "ok", written
        assert job.section(SECTION).position_mm == pytest.approx(moved_to)
        assert job.section(SECTION).deformation is not None
        held = job.section(SECTION)
        tilted = held.deformation_from(held.native_xy(), position_mm=moved_to, angles=(3.0, 0.0))
        assert job.write([tilted]).ok
        assert job.section(SECTION).angles == (3.0, 0.0)
        assert job.section(SECTION).deformation is not None
