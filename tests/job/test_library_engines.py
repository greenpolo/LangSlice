"""``langslice.engines``: the engines as library calls over several sections and
candidate planes, returning registrations that nothing writes until the script
chooses."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.geometry.affine import orientation_fractions
from langslice.core.geometry.landmarks import section_pairs, transform
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.masks import SectionMask
from langslice.job.registration import Registration, Registrations
from tests.allen_slab import plane_of
from tests.job.fit_truth import mean_error_px, tissue_pixels, true_native_map
from tests.registration_calls import elastix, fireants, fireants_affine
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"
OFF_TRUTH = {name: round(position - 0.2, 6) for name, position in POSITIONS.items()}
"""The slab job's sections placed 0.2 mm in front of the planes they were cut at, where a plane
search starts so that finding the planes means moving."""
DEPTH_TOLERANCE_MM = 0.025
"""How near a found depth must come to the cut plane: half a slab voxel (a bent section's best
linear fit lies 13 to 19 um behind its plane)."""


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
def test_elastix_over_sections_and_candidate_planes_writes_nothing() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        before = {name: job.section(name).affine for name in POSITIONS}
        planes = [POSITIONS[SECTION], POSITIONS["s1.png"]]
        made = elastix([job.section(SECTION), job.section("s1.png")], at=planes)
        assert isinstance(made, Registrations) and len(made) + len(made.failed) == 4
        assert {registration.at_position_mm for registration in made.for_section(SECTION)} <= set(
            planes
        )
        assert {name: job.section(name).affine for name in POSITIONS} == before

        def nearness_to_the_cut_plane(registration: Registration) -> float:
            return -abs((registration.at_position_mm or 0.0) - POSITIONS[registration.id])

        best = made.best_per_section(nearness_to_the_cut_plane)
        assert {
            registration.id: registration.at_position_mm for registration in best
        } == pytest.approx({SECTION: POSITIONS[SECTION], "s1.png": POSITIONS["s1.png"]})
        worst = made.best_per_section(lambda registration: -nearness_to_the_cut_plane(registration))
        assert {
            registration.id: registration.at_position_mm for registration in worst
        } == pytest.approx({SECTION: POSITIONS["s1.png"], "s1.png": POSITIONS[SECTION]})
        tilted = elastix(job.section(SECTION), at=[(planes[0], (2.0, 0.0))])
        assert len(tilted) == 1 and tilted[0].at_angles == (2.0, 0.0)
        planes_batch = job.atlas.planes(np.array(planes))
        batch = elastix(job.section(SECTION), at=planes_batch)
        assert [registration.at_position_mm for registration in batch] == pytest.approx(planes)
        single = elastix(job.section(SECTION), at=0.12)
        assert len(single) == 1 and single[0].at_position_mm == pytest.approx(0.12)


@pytest.mark.slow
def test_a_failed_candidate_keeps_the_rest_and_says_why() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        made = elastix(section, at=[POSITIONS[SECTION], 1e6])
        assert len(made) == 1 and made[0].at_position_mm == pytest.approx(POSITIONS[SECTION])
        assert len(made.failed) == 1 and made.failed[0].section == SECTION
        assert made.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT


@pytest.mark.slow
def test_each_section_can_take_its_own_mask() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        section = job.section(SECTION)
        width, height = section.fixed_size
        left = SectionMask.from_polygon(
            section, [[0, 0], [width / 2, 0], [width / 2, height], [0, height]]
        )
        mine = elastix([section, job.section("s1.png")], fixed_mask={SECTION: left})
        plain = elastix([section, job.section("s1.png")])
        assert not np.allclose(
            mine.for_section(SECTION)[0].matrix, plain.for_section(SECTION)[0].matrix
        )
        assert np.allclose(
            mine.for_section("s1.png")[0].matrix, plain.for_section("s1.png")[0].matrix
        )
        assert job.write(mine.for_section(SECTION)).ok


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
def test_fireants_greedy_lands_nearer_the_true_placement_and_an_unknown_metric_fails() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        truth, inside = truth_and_tissue(job)
        linear = affine_error(job, SECTION, truth, inside)
        made = fireants(job.section(SECTION), greedy=True)
        assert len(made) == 1 and not made.failed
        assert mean_error_px(made[0].map, truth, inside[SECTION]) < 0.85 * linear
        refused = fireants(job.section(SECTION), metric="lddmm")
        assert not refused and refused.failed[0].refusal.code == RefusalCode.FIT_FAILED


@pytest.mark.slow
def test_fireants_affine_agrees_with_elastix_and_writes_nothing() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        before = section.affine
        truth, inside = truth_and_tissue(job)
        fitted = elastix(section)
        made = fireants_affine(section, at=[POSITIONS[SECTION]])
        assert len(made) == 1 and not made.failed
        assert job.section(SECTION).affine == before
        assert np.allclose(made[0].matrix[:, :2], fitted[0].matrix[:, :2], atol=0.02)
        assert np.allclose(made[0].matrix[:, 2], fitted[0].matrix[:, 2], atol=1.0)
        elastix_error = mean_error_px(fitted[0].map, truth, inside[SECTION])
        assert mean_error_px(made[0].map, truth, inside[SECTION]) < elastix_error + 0.1
        assert job.write(made).ok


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
        for miss in made.failed:
            assert miss.refusal.code == RefusalCode.FIT_FAILED
        with pytest.raises(RefusedError) as both:
            engines.spomialign(job.section(SECTION), fit="both")
        assert both.value.code == RefusalCode.BAD_ARGUMENT and "both" in str(both.value)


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
        together = elastix(sections)
        apart = elastix(sections, at_once=1)
        assert not together.failed and len(together) == len(sections)
        for alone, beside in zip(apart, together, strict=True):
            assert np.array_equal(alone.matrix, beside.matrix)


def landmark_error(registration: Registration, record: Any) -> np.ndarray:
    gh, gw = registration.map.shape[:2]
    pairs = section_pairs(record)
    fractions = [pair.section_fraction_xy for pair in pairs]
    ends = (
        transform(orientation_fractions(record.rotation_deg, record.flip), fractions)
        * np.array([gw, gh])
        - 0.5
    )
    reached = np.array([registration.map[round(y), round(x)] for x, y in ends])
    wanted = np.array([pair.atlas_native_xy for pair in pairs])
    return np.linalg.norm(reached - wanted, axis=1)


def _saved_pair_ends(section: Any, record: Any) -> np.ndarray:
    """The section ends of *record*'s saved pairs, fixed image grid pixels."""
    width, height = section.fixed_size
    fractions = [pair.section_fraction_xy for pair in section_pairs(record)]
    return (
        transform(orientation_fractions(record.rotation_deg, record.flip), fractions)
        * np.array([width, height])
        - 0.5
    )


@pytest.mark.slow
def test_a_deformation_made_at_a_new_plane_moves_the_section_in_the_same_write() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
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


def test_a_section_placed_in_the_atlas_lands_back_on_its_own_pixels() -> None:
    with slab_job(positions=POSITIONS) as job:
        plane = job.atlas.planes(POSITIONS[SECTION])
        xy = np.array([[3.0, 4.0], [40.5, 12.25], [0.0, 0.0]])
        micrometres = plane.points_um(xy)
        depth_um = POSITIONS[SECTION] * 1000.0
        assert np.allclose(micrometres[:2], [[depth_um, 200.0, 150.0], [depth_um, 612.5, 2025.0]])
        back, off = plane.onto_plane(micrometres)
        assert np.allclose(back, xy) and np.allclose(off, 0.0)


@pytest.mark.slow
def test_a_saved_batch_loads_in_a_later_script_and_still_refuses_when_stale(
    tmp_path: Path,
) -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        made = elastix([job.section(SECTION), job.section("s1.png")])
        saved = made.save(tmp_path / "batch.pkl")
        other = tmp_path / "other.pkl"
        other.write_bytes(b"not a batch")
        with pytest.raises(RefusedError) as unread:
            Registrations.load(other, job)
        assert unread.value.code == RefusalCode.BAD_ARGUMENT
        back = Registrations.load(saved, job)
        assert [p.id for p in back] == [p.id for p in made]
        assert back[0].transform == made[0].transform
        assert back[0].picture() is not None
        assert job.write([job.section("s1.png").adjusted(shift_mm=(0.1, 0.0))]).ok
        result = job.write(list(back))
        assert result.rows[0]["status"] == "ok"
        assert result.rows[1]["error"] == "STALE_INPUT"


def test_elastix_follows_a_sections_own_corresponding_points_given_per_section() -> None:
    """Four pairs whose atlas ends lie 150 micrometres along the plane from where the true
    placement puts them move a rigid Elastix fit that far; without them it stays put."""
    from langslice.engines import ElastixAffineRegistration
    from langslice.engines.blocks import moving_image
    from langslice.engines.pixels import sample_pixels
    from tests.registration_calls import stain
    from tests.slab_job import place_affine

    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        grid_px = np.array([[0.2, 0.3], [0.7, 0.25], [0.5, 0.8], [0.8, 0.7]]) * [width, height]
        plane = moving_image(section, "annotation")
        native = plane.physical_to_index(section.to_atlas_um(grid_px, grid="fixed"))
        along = np.array([150.0 / plane.spacing[0], 0.0])
        for points, moved in ((None, np.zeros(2)), (along, along)):
            method = ElastixAffineRegistration(transform="rigid")
            if points is not None:
                method = dataclasses.replace(
                    method,
                    fixed_points=grid_px * section.spacing_mm,
                    moving_points=plane.index_to_physical(native + points),
                    points_weight=50.0,
                )
            made = engines.register(section, {SECTION: method}, preprocess=(stain(section),))
            assert not made.failed
            shift = (sample_pixels(made[0].map, grid_px) - native).mean(axis=0)
            assert np.allclose(shift, moved, atol=0.5)
