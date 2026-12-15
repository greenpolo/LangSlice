"""``langslice.engines``: the engines as library calls over several sections and
candidate planes, returning proposals that nothing writes until the script
chooses."""

from __future__ import annotations

import dataclasses
import gzip
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.geometry.affine import orientation_fractions
from langslice.core.geometry.landmarks import section_pairs, transform
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.masks import SectionMask
from langslice.job.proposal import Proposal
from langslice.job.proposals import Proposals
from tests.allen_slab import plane_of
from tests.job.fit_truth import mean_error_px, tissue_pixels, true_native_map
from tests.registration_calls import elastix, fireants, fireants_affine
from tests.slab_job import POSITIONS, fit_affine, slab_job
from tests.vendored import recorded

SECTION = "s0.png"
TRUE_PLACEMENT = np.array([[5 / 6, 0.0, 3.0 + 1 / 12], [0.0, 5 / 6, 1 / 12]])
"""The map from a slab job section's fit-grid pixels to native atlas pixels
under no field: the section drawn at 25 um, shrunk by 0.6 and put on the
atlas plane at half scale three pixels across."""


def truth_and_tissue(job: Any) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Where each fit-grid pixel of the slab job's sections really sits in the
    atlas, and per section the pixels well inside its tissue."""
    truth = true_native_map(job.section(SECTION).fit_size)
    return truth, {
        name: tissue_pixels(truth, plane_of(position)) for name, position in POSITIONS.items()
    }


def affine_error(job: Any, name: str, truth: np.ndarray, inside: dict[str, np.ndarray]) -> float:
    """How far the section's written linear placement lies from the truth."""
    return mean_error_px(job.section(name).frame().native_xy(), truth, inside[name])


@pytest.mark.slow
def test_elastix_over_sections_and_candidate_planes_writes_nothing() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        before = {name: job.section(name).affine for name in POSITIONS}
        planes = [POSITIONS[SECTION], POSITIONS["s1.png"]]
        made = elastix([job.section(SECTION), job.section("s1.png")], at=planes)
        assert isinstance(made, Proposals) and len(made) + len(made.failed) == 4
        assert {proposal.at_position_mm for proposal in made.for_section(SECTION)} <= set(planes)
        assert {name: job.section(name).affine for name in POSITIONS} == before

        def nearness_to_the_cut_plane(proposal: Proposal) -> float:
            return -abs((proposal.at_position_mm or 0.0) - POSITIONS[proposal.id])

        best = made.best_per_section(nearness_to_the_cut_plane)
        assert {proposal.id: proposal.at_position_mm for proposal in best} == pytest.approx(
            {SECTION: POSITIONS[SECTION], "s1.png": POSITIONS["s1.png"]}
        )
        worst = made.best_per_section(lambda proposal: -nearness_to_the_cut_plane(proposal))
        assert {proposal.id: proposal.at_position_mm for proposal in worst} == pytest.approx(
            {SECTION: POSITIONS["s1.png"], "s1.png": POSITIONS[SECTION]}
        )
        tilted = elastix(job.section(SECTION), at=[(planes[0], (2.0, 0.0))])
        assert len(tilted) == 1 and tilted[0].at_angles == (2.0, 0.0)
        planes_batch = job.atlas.planes(np.array(planes))
        batch = elastix(job.section(SECTION), at=planes_batch)
        assert [proposal.at_position_mm for proposal in batch] == pytest.approx(planes)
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
        width, height = section.fit_size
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
def test_fireants_proposes_a_deformation_that_lands_nearer_the_true_placement() -> None:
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
def test_spomialign_proposes_transforms_without_writing() -> None:
    from langslice.engines.spomialign.matching import weights_missing

    if weights_missing():
        pytest.skip("SPOmiAlign's RoMa weights are not downloaded")
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        truth, inside = truth_and_tissue(job)
        before = job.section(SECTION).affine
        made = engines.spomialign([job.section(SECTION), job.section("s1.png")])
        assert len(made) + len(made.failed) == 2
        assert job.section(SECTION).affine == before
        assert all(proposal.transform is not None for proposal in made)
        for proposal in made:
            assert mean_error_px(proposal.map, truth, inside[proposal.id]) < 1.5
        for miss in made.failed:
            assert miss.refusal.code == RefusalCode.FIT_FAILED
        with pytest.raises(RefusedError) as both:
            engines.spomialign(job.section(SECTION), fit="both")
        assert both.value.code == RefusalCode.BAD_ARGUMENT and "both" in str(both.value)


@pytest.mark.slow
def test_stalign_proposes_a_deformation_nearer_the_truth_without_writing() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        truth, inside = truth_and_tissue(job)
        linear = affine_error(job, SECTION, truth, inside)
        made = engines.stalign(job.section(SECTION), iterations=20)
        assert len(made) == 1 and not made.failed
        assert made[0].deformation is not None
        assert mean_error_px(made[0].map, truth, inside[SECTION]) < 0.85 * linear
        assert job.section(SECTION).deformation is None
        unplaced = engines.stalign(job.section("s1.png"), iterations=20)
        assert not unplaced and unplaced.failed[0].refusal.code == RefusalCode.PRECONDITION


@pytest.mark.slow
def test_lddmm_through_the_stages_bends_nearer_the_truth_and_a_zero_taper_keeps_the_placement() -> (
    None
):
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        truth, inside = truth_and_tissue(job)
        linear = affine_error(job, SECTION, truth, inside)
        method = engines.LDDMMRegistration(kernel_um=300.0, iterations=40, device="cpu")
        made = engines.register(job.section(SECTION), method)
        assert len(made) == 1 and made[0].deformation is not None
        assert mean_error_px(made[0].map, truth, inside[SECTION]) < 0.6 * linear
        still = np.zeros(job.section(SECTION).fit_size[::-1])
        held = engines.register(job.section(SECTION), method, taper=still)
        assert mean_error_px(held[0].map, truth, inside[SECTION]) == pytest.approx(linear, abs=1e-6)


@pytest.mark.slow
def test_stalign_both_proposes_the_whole_map_and_refuses_a_bent_section() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        made = engines.stalign(job.section(SECTION), iterations=20, fit="both")
        assert len(made) == 1 and not made.failed
        assert job.write(made).ok
        again = engines.stalign(job.section(SECTION), iterations=20, fit="both")
        assert not again and again.failed[0].refusal.code == "PRECONDITION"


def landmark_error(proposal: Proposal, record: Any) -> np.ndarray:
    gh, gw = proposal.map.shape[:2]
    pairs = section_pairs(record)
    fractions = [pair.section_fraction_xy for pair in pairs]
    ends = (
        transform(orientation_fractions(record.rotation_deg, record.flip), fractions)
        * np.array([gw, gh])
        - 0.5
    )
    reached = np.array([proposal.map[round(y), round(x)] for x, y in ends])
    wanted = np.array([pair.atlas_native_xy for pair in pairs])
    return np.linalg.norm(reached - wanted, axis=1)


@pytest.mark.slow
def test_stalign_landmarks_pull_each_pair_together() -> None:
    ends = [((100.0, 100.0), (112.0, 108.0)), ((200.0, 120.0), (212.0, 128.0))]
    ends.append(((160.0, 150.0), (172.0, 158.0)))
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION, "s1.png"])
        picture = job.look(mode="overlay", sections=[SECTION])["pictures"][0]["id"]
        placed = job.set_landmarks(
            section=SECTION,
            pairs=[
                {
                    "atlas": {"picture": picture, "x": atlas[0], "y": atlas[1]},
                    "section": {"picture": picture, "x": section[0], "y": section[1]},
                }
                for atlas, section in ends
            ],
            view=False,
        )
        assert placed["status"] == "ok", placed
        section = job.section(SECTION)
        record = section.reach.records.get(section.id)
        free = engines.stalign(section, iterations=60)
        pulled = engines.stalign(section, iterations=60, landmarks=True, landmark_sd_um=5.0)
        assert len(pulled) == 1 and not pulled.failed
        assert landmark_error(pulled[0], record).max() < landmark_error(free[0], record).min() / 4
        bare = engines.stalign(job.section("s1.png"), iterations=20, landmarks=True)
        assert not bare and bare.failed[0].refusal.code == "PRECONDITION"


@pytest.mark.slow
def test_emlddmm_proposes_each_sections_cut_of_one_warp_without_writing() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        truth, inside = truth_and_tissue(job)
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm(held, slot_um=50.0, iterations=4)
        assert sorted(proposal.id for proposal in made) == sorted(POSITIONS)
        assert not made.failed
        assert all(proposal.deformation is not None for proposal in made)
        assert all(job.section(name).deformation is None for name in POSITIONS)
        for proposal in made:
            assert proposal.map.shape[:2] == truth.shape[:2]
            assert mean_error_px(proposal.map, truth, inside[proposal.id]) < 1.0
        first = held[0].id
        masked = engines.emlddmm(
            held, slot_um=50.0, iterations=4, mask={first: inside[first].astype(np.float32)}
        )
        marks = {proposal.id: proposal.meta["inputs"]["mask"] for proposal in masked}
        assert marks[first] == "script"
        assert all(mark == "none" for name, mark in marks.items() if name != first)


@pytest.mark.slow
def test_emlddmm_calls_on_the_slab_stack_are_emlddmm_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each call's stack affine, slice motions, points and maps, on the CPU at
    float64, are what the vendored emlddmm gave (``tests/vendored.py``), from
    the sections' true linear placement (``TRUE_PLACEMENT``) so the stack
    the fit starts from is the recorded one."""
    from langslice.engines.emlddmm import engine
    from langslice.runtime import executor

    real = executor.run
    fits: list[Any] = []

    def at_float64(function: Any, *args: Any, **kwargs: Any) -> Any:
        if function is engine.run:
            args = (dataclasses.replace(args[0], device="cpu", single_precision=False),)
            fits.append(real(function, *args, **kwargs))
            return fits[-1]
        return real(function, *args, **kwargs)

    monkeypatch.setattr(executor, "run", at_float64)
    with slab_job(positions=POSITIONS) as job:
        assert job.write(
            [job.section(name).transform_from(TRUE_PLACEMENT) for name in POSITIONS]
        ).ok
        held = [job.section(name) for name in POSITIONS]
        calls = {
            "warp": lambda: engines.emlddmm(held, slot_um=50.0, iterations=4),
            "transform": lambda: engines.emlddmm(held, slot_um=50.0, iterations=4, fit="transform"),
            "both": lambda: engines.emlddmm(held, slot_um=50.0, iterations=4, fit="both"),
            "free": lambda: engines.emlddmm(
                held, slot_um=50.0, iterations=4, plane="free", fit="both"
            ),
            "plane": lambda: engines.emlddmm_plane(held, slot_um=50.0, iterations=4),
        }
        for name, call in calls.items():
            case = recorded(f"emlddmm_wrapper_{name}")
            made = call()
            result = fits[-1]
            assert sorted(proposal.id for proposal in made) == sorted(POSITIONS), name
            assert np.abs(result.affine - case["A"]).max() < 1e-9, name
            assert np.abs(result.slice_affines - case["A2d"]).max() < 1e-6, name
            for index, points in enumerate(result.warped_um):
                assert np.allclose(points, case[f"warped_um{index}"], rtol=0.0, atol=1e-2), name
            for proposal in made:
                ours = np.asarray(proposal.map, np.float32)[::8, ::8]
                assert np.abs(ours - case[f"map_{proposal.id}"]).max() < 1e-3, name
                if proposal.at_position_mm is not None:
                    theirs = float(case[f"position_{proposal.id}"])
                    assert proposal.at_position_mm == pytest.approx(theirs, abs=1e-9)
            if made[0].at_angles is not None:
                assert made[0].at_angles == pytest.approx(tuple(case["angles"]), abs=1e-9)


@pytest.mark.slow
def test_emlddmm_proposes_slice_motions_as_transforms_and_both_as_deformations() -> None:
    """Slice motions, and a warp started from them, land within 1.5 atlas
    pixels of the truth: on the slab four steps of slice motions move the
    first section from Elastix's 0.5 pixels to 1.2, and the warp after them
    leaves it at 1.4."""
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        truth, inside = truth_and_tissue(job)
        held = [job.section(name) for name in POSITIONS]
        moved = engines.emlddmm(held, slot_um=50.0, iterations=4, fit="transform")
        assert sorted(proposal.id for proposal in moved) == sorted(POSITIONS)
        assert all(
            proposal.deformation is None and proposal.transform is not None for proposal in moved
        )
        for proposal in moved:
            assert mean_error_px(proposal.map, truth, inside[proposal.id]) < 1.5
        assert job.write(moved).ok
        both = engines.emlddmm(held, slot_um=50.0, iterations=4, fit="both")
        assert sorted(proposal.id for proposal in both) == sorted(POSITIONS)
        assert all(proposal.deformation is not None for proposal in both)
        for proposal in both:
            assert mean_error_px(proposal.map, truth, inside[proposal.id]) < 1.5
        assert job.write(both).ok


@pytest.mark.slow
def test_stalign_plane_proposes_each_sections_plane_and_writes_it_whole() -> None:
    with slab_job(positions=POSITIONS) as job:
        held = [job.section(name) for name in POSITIONS]
        made = engines.stalign_plane(held)
        named = [proposal.id for proposal in made] + [miss.section for miss in made.failed]
        assert made and sorted(named) == sorted(POSITIONS), made.failed
        assert all(proposal.at_position_mm is not None for proposal in made)
        assert all(proposal.at_angles is not None for proposal in made)
        assert all(proposal.transform is not None for proposal in made)
        assert [job.section(name).position_mm for name in POSITIONS] == list(POSITIONS.values())
        written = job.write(made)
        assert written.ok and all(row["status"] == "ok" for row in written.rows), written
        for proposal in made:
            section = job.section(proposal.id)
            assert section.angles == pytest.approx(proposal.at_angles)
            assert section.position_mm == pytest.approx(proposal.at_position_mm)


@pytest.mark.slow
def test_emlddmm_plane_finds_the_planes_and_the_square_cut_of_the_stack() -> None:
    with slab_job(positions=POSITIONS) as job:
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm_plane(held, slot_um=50.0, iterations=4)
        assert sorted(proposal.id for proposal in made) == sorted(POSITIONS), made.failed
        assert len({proposal.at_angles for proposal in made}) == 1
        assert all(abs(angle) < 0.5 for angle in made[0].at_angles)
        assert all(proposal.position_mm == proposal.at_position_mm for proposal in made)
        assert {proposal.id: proposal.at_position_mm for proposal in made} == pytest.approx(
            POSITIONS, abs=0.005
        )
        assert [job.section(name).position_mm for name in POSITIONS] == list(POSITIONS.values())


@pytest.mark.slow
def test_a_deformation_made_at_a_new_plane_moves_the_section_in_the_same_write() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        moved_to = POSITIONS[SECTION] + 0.05
        bent = section.deformation_from(section.frame().native_xy() + 0.5, position_mm=moved_to)
        assert bent.at_position_mm == bent.position_mm == pytest.approx(moved_to)
        written = job.write([bent])
        assert written.ok and written.rows[0]["status"] == "ok", written
        assert job.section(SECTION).position_mm == pytest.approx(moved_to)
        assert job.section(SECTION).deformation is not None
        held = job.section(SECTION)
        tilted = held.deformation_from(
            held.frame().native_xy(), position_mm=moved_to, angles=(3.0, 0.0)
        )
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
def test_stalign_3d_answers_for_every_section_and_refuses_a_plane_off_the_atlas() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        held = [job.section(name) for name in POSITIONS]
        made = engines.stalign_3d(held, iterations=0)
        named = [proposal.id for proposal in made] + [miss.section for miss in made.failed]
        assert sorted(named) == sorted(POSITIONS)
        assert all(miss.refusal.code == RefusalCode.FIT_FAILED for miss in made.failed)
        assert all("outside the atlas" in miss.refusal.message for miss in made.failed)
        assert [job.section(name).position_mm for name in POSITIONS] == list(POSITIONS.values())


@pytest.mark.slow
def test_emlddmm_lets_the_warp_bend_out_of_plane_and_stays_near_the_truth() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        truth, inside = truth_and_tissue(job)
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm(held, slot_um=50.0, iterations=4, out_of_plane=True)
        assert sorted(proposal.id for proposal in made) == sorted(POSITIONS), made.failed
        for proposal in made:
            assert mean_error_px(proposal.map, truth, inside[proposal.id]) < 1.0
        assert job.write(made).ok


@pytest.mark.slow
def test_emlddmm_free_plane_finds_the_plane_and_the_warp_in_one_write() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm(held, slot_um=50.0, iterations=4, plane="free", fit="both")
        assert sorted(proposal.id for proposal in made) == sorted(POSITIONS), made.failed
        assert len({proposal.at_angles for proposal in made}) == 1
        found = {proposal.id: proposal.position_mm for proposal in made}
        assert found == pytest.approx(POSITIONS, abs=0.01)
        written = job.write(made, angles=made[0].at_angles)
        assert written.ok and all(row["status"] == "ok" for row in written.rows), written
        assert all(job.section(name).deformation is not None for name in POSITIONS)
        with pytest.raises(RefusedError) as refused:
            engines.emlddmm(held, slot_um=50.0, iterations=4, plane="free")
        assert refused.value.code == RefusalCode.BAD_ARGUMENT


@pytest.mark.slow
def test_a_saved_batch_loads_in_a_later_script_and_still_refuses_when_stale(
    tmp_path: Path,
) -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        made = elastix([job.section(SECTION), job.section("s1.png")])
        saved = made.save(tmp_path / "batch.pkl")
        assert saved.read_bytes()[:2] == b"\x1f\x8b"
        uncompressed = tmp_path / "uncompressed.pkl"
        with gzip.open(saved, "rb") as packed:
            uncompressed.write_bytes(packed.read())
        assert [p.id for p in Proposals.load(uncompressed, job)] == [p.id for p in made]
        back = Proposals.load(saved, job)
        assert [p.id for p in back] == [p.id for p in made]
        assert back[0].transform == made[0].transform
        assert back[0].picture() is not None
        assert job.write([job.section("s1.png").adjusted(shift_mm=(0.1, 0.0))]).ok
        result = job.write(list(back))
        assert result.rows[0]["status"] == "ok"
        assert result.rows[1]["error"] == "STALE_INPUT"
