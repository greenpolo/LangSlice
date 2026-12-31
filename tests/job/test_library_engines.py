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
from tests.allen_slab import AllenSlab, plane_of
from tests.job.fit_truth import mean_error_px, tissue_pixels, true_native_map
from tests.registration_calls import elastix, fireants, fireants_affine
from tests.slab_job import POSITIONS, TRUE_PLACEMENT, fit_affine, slab_job
from tests.vendored import recorded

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


def emlddmm_atlases(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, ...]]:
    """The shape of the atlas image each emlddmm fit is handed, filled as the fits start: the
    slab's own (``AllenSlab().template.shape``) when the job's atlas reaches the engine."""
    from langslice.engines.emlddmm_fit import api
    from langslice.runtime import executor

    real = executor.run
    shapes: list[tuple[int, ...]] = []

    def recording(function: Any, *args: Any, **kwargs: Any) -> Any:
        if function is api.registered:
            shapes.append(np.shape(args[2].array))
        return real(function, *args, **kwargs)

    monkeypatch.setattr(executor, "run", recording)
    return shapes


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
def test_stalign_gives_a_deformation_nearer_the_truth_without_writing() -> None:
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
        still = np.zeros(job.section(SECTION).fixed_size[::-1])
        held = engines.register(job.section(SECTION), method, taper=still)
        assert mean_error_px(held[0].map, truth, inside[SECTION]) == pytest.approx(linear, abs=1e-6)


@pytest.mark.parametrize(
    ("cores", "free_gib", "together"),
    [
        (1, 64.0, 1),
        (8, 64.0, 1),
        (15, 64.0, 1),
        (16, 64.0, 2),
        (32, 64.0, 4),
        (32, 0.7, 3),
        (32, 0.2, 1),
        (16, None, 1),
    ],
)
def test_elastix_fits_as_many_sections_together_as_its_workers(
    monkeypatch: pytest.MonkeyPatch, cores: int, free_gib: float | None, together: int
) -> None:
    """One worker process for each eight of the machine's cores, and beside the first only
    those the memory free has room for; one fit at a time where the cores hold one worker."""
    from langslice.engines import elastix as elastix_engine

    monkeypatch.setenv("LANGSLICE_CPU_CORES", str(cores))
    monkeypatch.setattr(elastix_engine, "free_memory_gib", lambda: free_gib)
    assert engines.ElastixAffineRegistration().parallel_fits == together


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


@pytest.mark.slow
def test_lddmm_fits_on_several_threads_each_capture_their_graph_and_match_one_at_a_time() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = [job.section(name) for name in POSITIONS] * 3
        method = engines.LDDMMRegistration(kernel_um=300.0, iterations=30, device="cuda")
        apart = engines.register(sections, method, at_once=1)
        together = engines.register(sections, method, at_once=4)
        assert not together.failed and len(together) == len(sections)
        for alone, beside in zip(apart, together, strict=True):
            assert np.allclose(alone.map, beside.map, atol=1e-3)


@pytest.mark.slow
def test_stalign_both_gives_the_whole_map_and_refuses_a_bent_section() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        made = engines.stalign(job.section(SECTION), iterations=20, fit="both")
        assert len(made) == 1 and not made.failed
        assert job.write(made).ok
        again = engines.stalign(job.section(SECTION), iterations=20, fit="both")
        assert not again and again.failed[0].refusal.code == "PRECONDITION"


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
def test_stalign_takes_a_scripts_own_landmark_pairs_as_it_takes_saved_ones() -> None:
    """Pairs read off a picture (its pixels carried to the image file and the atlas) pull the fit
    exactly as the same pairs saved on the section do."""
    ends = [((100.0, 100.0), (112.0, 108.0)), ((200.0, 120.0), (212.0, 128.0))]
    ends.append(((160.0, 150.0), (172.0, 158.0)))
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        reply = job.look(mode="overlay", sections=[SECTION])
        number = reply["pictures"][0]["id"]
        placed = job.set_landmarks(
            section=SECTION,
            pairs=[
                {
                    "atlas": {"picture": number, "x": atlas[0], "y": atlas[1]},
                    "section": {"picture": number, "x": section[0], "y": section[1]},
                }
                for atlas, section in ends
            ],
            view=False,
        )
        assert placed["status"] == "ok", placed
        section = job.section(SECTION)
        record = section.reach.records.get(section.id)
        saved = engines.stalign(section, iterations=60, landmarks=True, landmark_sd_um=5.0)
        grid_px = _saved_pair_ends(section, record)
        atlas_um = section.transform_points(
            np.array([pair.atlas_native_xy for pair in section_pairs(record)]),
            src="native",
            dst="atlas_um",
        )
        file_px = section.transform_points(grid_px, src="fixed", dst="file")
        own = engines.stalign(
            section, iterations=60, landmarks={SECTION: (file_px, atlas_um)}, landmark_sd_um=5.0
        )
        assert len(own) == 1 and not own.failed
        assert np.allclose(own[0].map, saved[0].map, atol=1e-3)
        loose = engines.stalign(
            section,
            iterations=60,
            landmarks={SECTION: (file_px, atlas_um, [5.0, 5.0, 5e5])},
        )
        assert landmark_error(loose[0], record)[2] > landmark_error(own[0], record)[2]


def test_stalign_refuses_own_landmark_pairs_it_cannot_read() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        for given, words in (
            ([[1.0, 2.0]], "a list"),
            ((np.zeros((2, 2)), np.zeros((2, 2))), "atlas_um"),
            ((np.zeros((2, 2)), np.zeros((2, 3)), [1.0]), "one per pair"),
        ):
            batch = engines.stalign(section, iterations=1, landmarks={SECTION: given})
            assert not batch and batch.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT
            assert words in str(batch.failed[0].refusal)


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
def test_stalign_landmarks_pull_through_the_deformation_a_section_holds() -> None:
    """On a section holding a warp the pairs are found through it: 60 steps bring each pair from
    about 12 atlas pixels apart (the free fit) to a tenth of that, read at the nearest pixel."""
    ends = [((100.0, 100.0), (112.0, 108.0)), ((200.0, 120.0), (212.0, 128.0))]
    ends.append(((160.0, 150.0), (172.0, 158.0)))
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        assert job.write(list(engines.stalign(job.section(SECTION), iterations=20))).ok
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
        assert section.deformation is not None
        record = section.reach.records.get(section.id)
        free = engines.stalign(section, iterations=60)
        pulled = engines.stalign(section, iterations=60, landmarks=True, landmark_sd_um=5.0)
        assert len(pulled) == 1 and not pulled.failed
        apart = landmark_error(free[0], record).min()
        assert apart > 5.0
        assert landmark_error(pulled[0], record).max() < apart / 10


@pytest.mark.slow
def test_emlddmm_gives_each_sections_cut_of_one_warp_without_writing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four steps of the warp on the slab take each section from Elastix's 0.52 pixels to 0.39."""
    atlases = emlddmm_atlases(monkeypatch)
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        truth, inside = truth_and_tissue(job)
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm(held, slot_um=50.0, iterations=4)
        assert atlases == [AllenSlab().template.shape]
        assert sorted(registration.id for registration in made) == sorted(POSITIONS)
        assert not made.failed
        assert all(registration.deformation is not None for registration in made)
        assert all(job.section(name).deformation is None for name in POSITIONS)
        for registration in made:
            assert registration.map.shape[:2] == truth.shape[:2]
            linear = affine_error(job, registration.id, truth, inside)
            assert mean_error_px(registration.map, truth, inside[registration.id]) < 0.85 * linear
        first = held[0].id
        masked = engines.emlddmm(
            held, slot_um=50.0, iterations=4, mask={first: inside[first].astype(np.float32)}
        )
        marks = {registration.id: registration.meta["inputs"]["mask"] for registration in masked}
        assert marks[first] == "script"
        assert all(mark == "none" for name, mark in marks.items() if name != first)


@pytest.mark.slow
def test_emlddmm_calls_on_the_slab_stack_are_emlddmm_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each call's stack affine, slice motions, points and maps, on the CPU at
    float64, are what the vendored emlddmm gave (``tests/vendored.py``), from
    the sections' true linear placement (``TRUE_PLACEMENT``) so the stack
    the fit starts from is the recorded one. The vendored emlddmm fitted the slab itself; each
    call's atlas is about the slab's centre."""
    from langslice.engines.emlddmm_fit import api
    from langslice.runtime import executor

    real = executor.run
    fits: list[Any] = []
    centres: list[np.ndarray] = []

    def at_float64(function: Any, *args: Any, **kwargs: Any) -> Any:
        if function is api.registered:
            method, *rest = args
            centres.append(-np.asarray(rest[1].affine)[:3, 3])
            fixed_method = dataclasses.replace(method, device="cpu", dtype="float64")
            fits.append(real(function, fixed_method, *rest, **kwargs))
            return fits[-1]
        return real(function, *args, **kwargs)

    monkeypatch.setattr(executor, "run", at_float64)
    slab_centre_um = (np.array(AllenSlab().annotation.shape) - 1) / 2.0 * 50.0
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
            record = fits[-1].parameters["StackLDDMMRegistration"]
            assert centres[-1] == pytest.approx(slab_centre_um), name
            assert sorted(registration.id for registration in made) == sorted(POSITIONS), name
            assert np.abs(record["affine"] - case["A"]).max() < 1e-9, name
            assert np.abs(record["slice_affines"] - case["A2d"]).max() < 1e-6, name
            for registration in made:
                ours = np.asarray(registration.map, np.float32)[::8, ::8]
                assert np.abs(ours - case[f"map_{registration.id}"]).max() < 1e-3, name
                if registration.at_position_mm is not None:
                    theirs = float(case[f"position_{registration.id}"])
                    assert registration.at_position_mm == pytest.approx(theirs, abs=1e-9)
            if made[0].at_angles is not None:
                assert made[0].at_angles == pytest.approx(tuple(case["angles"]), abs=1e-9)


@pytest.mark.slow
def test_emlddmm_gives_slice_motions_as_transforms_and_both_as_deformations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Slice motions hold Elastix's placement (0.52 to 0.53 pixels on the slab: the stack is
    already where it was cut) and a warp after them bends nearer the truth (0.41)."""
    atlases = emlddmm_atlases(monkeypatch)
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        truth, inside = truth_and_tissue(job)
        linear = {name: affine_error(job, name, truth, inside) for name in POSITIONS}
        held = [job.section(name) for name in POSITIONS]
        moved = engines.emlddmm(held, slot_um=50.0, iterations=4, fit="transform")
        assert sorted(registration.id for registration in moved) == sorted(POSITIONS)
        assert all(
            registration.deformation is None and registration.transform is not None
            for registration in moved
        )
        for registration in moved:
            error = mean_error_px(registration.map, truth, inside[registration.id])
            assert error <= linear[registration.id] + 0.05
        assert job.write(moved).ok
        both = engines.emlddmm(held, slot_um=50.0, iterations=4, fit="both")
        assert sorted(registration.id for registration in both) == sorted(POSITIONS)
        assert all(registration.deformation is not None for registration in both)
        for registration in both:
            error = mean_error_px(registration.map, truth, inside[registration.id])
            assert error < 0.85 * linear[registration.id]
        assert job.write(both).ok
        assert atlases == [AllenSlab().template.shape] * 2


@pytest.mark.slow
def test_stalign_plane_finds_each_sections_plane_and_writes_it_whole() -> None:
    """From 0.2 mm in front of the cut planes the search lands within one step of its finest
    grid of each plane."""
    from langslice.engines.stalign_fit.plane import SEARCH_FIT

    finest_shift_mm, finest_tilt_deg = SEARCH_FIT.rounds[-1]
    with slab_job(positions=OFF_TRUTH) as job:
        held = [job.section(name) for name in POSITIONS]
        made = engines.stalign_plane(held)
        assert sorted(registration.id for registration in made) == sorted(POSITIONS), made.failed
        assert all(registration.transform is not None for registration in made)
        for registration in made:
            assert registration.at_position_mm is not None and registration.at_angles is not None
            off = abs(registration.at_position_mm - POSITIONS[registration.id])
            assert off <= finest_shift_mm + 1e-6, registration.id
            assert np.abs(registration.at_angles).max() <= finest_tilt_deg + 1e-6, registration.id
        assert [job.section(name).position_mm for name in POSITIONS] == list(OFF_TRUTH.values())
        written = job.write(made)
        assert written.ok and all(row["status"] == "ok" for row in written.rows), written
        for registration in made:
            section = job.section(registration.id)
            assert section.angles == pytest.approx(registration.at_angles)
            assert section.position_mm == pytest.approx(registration.at_position_mm)


@pytest.mark.slow
def test_emlddmm_plane_finds_the_planes_and_the_square_cut_of_the_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """From 0.2 mm in front of the cut planes 100 steps bring the stack back to them."""
    atlases = emlddmm_atlases(monkeypatch)
    with slab_job(positions=OFF_TRUTH) as job:
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm_plane(held, slot_um=50.0, iterations=100)
        assert atlases == [AllenSlab().template.shape]
        assert sorted(registration.id for registration in made) == sorted(POSITIONS), made.failed
        assert len({registration.at_angles for registration in made}) == 1
        assert all(abs(angle) < 0.5 for angle in made[0].at_angles)
        assert all(registration.position_mm == registration.at_position_mm for registration in made)
        assert {
            registration.id: registration.at_position_mm for registration in made
        } == pytest.approx(POSITIONS, abs=DEPTH_TOLERANCE_MM)
        assert [job.section(name).position_mm for name in POSITIONS] == list(OFF_TRUTH.values())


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


def test_stalign_3d_lists_a_section_it_cannot_read_as_failed_and_goes_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langslice.engines.stalign_fit import slice3d

    def unreadable(section: Any, image: str, *, damage: bool) -> Any:
        raise ValueError("the fixed image's tissue and slide read alike")

    monkeypatch.setattr(slice3d, "target", unreadable)
    with slab_job(positions=POSITIONS) as job:
        for name in POSITIONS:
            assert job.write([job.section(name).adjusted(rotate_deg=1.0)]).ok
        made = engines.stalign_3d([job.section(name) for name in POSITIONS], iterations=0)
        assert not list(made)
        assert sorted(failed.section for failed in made.failed) == sorted(POSITIONS)
        assert {failed.refusal.code for failed in made.failed} == {RefusalCode.FIT_FAILED}


@pytest.mark.slow
def test_stalign_3d_fits_the_jobs_atlas_and_holds_each_sections_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no steps the surface is the section's own plane, so each map is its linear
    placement; 20 steps on the slab keep each section within 0.01 pixels of its error and 10 um
    of its depth."""
    from langslice.engines.stalign_fit import slice3d

    real = slice3d.fitted_points
    atlases: list[tuple[int, ...]] = []

    def recording(call: Any, fixed: Any, size: Any, um: Any, start: Any, atlas: Any) -> Any:
        atlases.append(np.shape(atlas.array)[:3])
        return real(call, fixed, size, um, start, atlas)

    monkeypatch.setattr(slice3d, "fitted_points", recording)
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        truth, inside = truth_and_tissue(job)
        held = [job.section(name) for name in POSITIONS]
        still = engines.stalign_3d(held, iterations=0)
        assert not still.failed, still.failed
        assert atlases == [AllenSlab().template.shape] * len(POSITIONS)
        for registration in still:
            assert registration.position_mm == pytest.approx(POSITIONS[registration.id], abs=1e-6)
            placed = job.section(registration.id).native_xy()
            assert np.allclose(registration.map, placed, atol=1e-3)
        moved = engines.stalign_3d(held, iterations=20)
        assert not moved.failed, moved.failed
        for registration in moved:
            linear = affine_error(job, registration.id, truth, inside)
            assert mean_error_px(registration.map, truth, inside[registration.id]) <= linear + 0.05
            assert registration.position_mm == pytest.approx(
                POSITIONS[registration.id], abs=DEPTH_TOLERANCE_MM
            )
        assert [job.section(name).position_mm for name in POSITIONS] == list(POSITIONS.values())


@pytest.mark.slow
def test_emlddmm_lets_the_warp_bend_out_of_plane_and_lands_nearer_the_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four steps of a warp free to leave the plane take each section from 0.52 pixels to 0.41."""
    atlases = emlddmm_atlases(monkeypatch)
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        truth, inside = truth_and_tissue(job)
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm(held, slot_um=50.0, iterations=4, out_of_plane=True)
        assert atlases == [AllenSlab().template.shape]
        assert sorted(registration.id for registration in made) == sorted(POSITIONS), made.failed
        for registration in made:
            linear = affine_error(job, registration.id, truth, inside)
            assert mean_error_px(registration.map, truth, inside[registration.id]) < 0.85 * linear
        assert job.write(made).ok


@pytest.mark.slow
def test_emlddmm_free_plane_finds_the_plane_and_the_warp_in_one_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """From 0.2 mm in front of the cut planes 100 steps of the free fit bring the stack back."""
    atlases = emlddmm_atlases(monkeypatch)
    with slab_job(positions=OFF_TRUTH) as job:
        fit_affine(job, list(POSITIONS))
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm(held, slot_um=50.0, iterations=100, plane="free", fit="both")
        assert atlases == [AllenSlab().template.shape]
        assert sorted(registration.id for registration in made) == sorted(POSITIONS), made.failed
        assert len({registration.at_angles for registration in made}) == 1
        found = {registration.id: registration.position_mm for registration in made}
        assert found == pytest.approx(POSITIONS, abs=DEPTH_TOLERANCE_MM)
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
