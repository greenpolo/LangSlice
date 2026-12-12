"""``langslice.engines``: the engines as library calls over several sections and
candidate planes, returning proposals that nothing writes until the script
chooses."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.fits.landmarks import orientation, section_pairs, transform
from langslice.core.refusal import RefusalCode, Refused
from langslice.library.proposal import Proposal
from langslice.library.proposals import Proposals
from langslice.plugin_api import SectionMask
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

SECTION = "s0.png"


def test_elastix_over_sections_and_candidate_planes_writes_nothing() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        before = {name: job.section(name).affine for name in POSITIONS}
        planes = [POSITIONS[SECTION], POSITIONS[SECTION] + 0.05]
        made = engines.elastix([job.section(SECTION), job.section("s1.png")], at=planes)
        assert isinstance(made, Proposals) and len(made) + len(made.failed) == 4
        assert {proposal.at_position_mm for proposal in made.for_section(SECTION)} <= set(planes)
        assert {name: job.section(name).affine for name in POSITIONS} == before
        best = made.best_per_section(lambda proposal: -abs(proposal.at_position_mm or 0.0))
        assert sorted(proposal.id for proposal in best) == sorted({p.id for p in made})
        tilted = engines.elastix(job.section(SECTION), at=[(planes[0], (2.0, 0.0))])
        assert len(tilted) == 1 and tilted[0].at_angles == (2.0, 0.0)
        planes_batch = job.atlas.planes(np.array(planes))
        assert len(engines.elastix(job.section(SECTION), at=planes_batch)) == 2


def test_a_failed_candidate_keeps_the_rest_and_says_why() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        made = engines.elastix(section, at=[POSITIONS[SECTION], 1e6])
        assert len(made) == 1 and len(made.failed) == 1
        assert made.failed[0].section == SECTION and made.failed[0].refusal.code


def test_each_section_can_take_its_own_mask() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        section = job.section(SECTION)
        width, height = section.fit_size
        left = SectionMask.from_polygon(
            section, [[0, 0], [width / 2, 0], [width / 2, height], [0, height]]
        )
        mine = engines.elastix([section, job.section("s1.png")], mask={SECTION: left})
        plain = engines.elastix([section, job.section("s1.png")])
        assert not np.allclose(
            mine.for_section(SECTION)[0].matrix, plain.for_section(SECTION)[0].matrix
        )
        assert np.allclose(
            mine.for_section("s1.png")[0].matrix, plain.for_section("s1.png")[0].matrix
        )
        assert job.write(mine.for_section(SECTION)).ok


def test_fireants_proposes_a_deformation_per_section() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        made = engines.fireants(job.section(SECTION), detail="coarse")
        assert len(made) == 1 and not made.failed
        assert made[0].deformation is not None and made[0].map.ndim == 3


def test_fireants_greedy_proposes_a_deformation_and_an_unknown_method_is_refused() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        made = engines.fireants(job.section(SECTION), detail="coarse", method="greedy")
        assert len(made) == 1 and not made.failed
        assert made[0].map.ndim == 3
        refused = engines.fireants(job.section(SECTION), method="lddmm")
        assert not refused and refused.failed[0].refusal.code == "BAD_ARGUMENT"


def test_fireants_affine_agrees_with_elastix_and_writes_nothing() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        before = section.affine
        elastix = engines.elastix(section)
        made = engines.fireants_affine(section, at=[POSITIONS[SECTION]])
        assert len(made) == 1 and not made.failed
        assert job.section(SECTION).affine == before
        assert np.allclose(made[0].matrix[:, :2], elastix[0].matrix[:, :2], atol=0.02)
        assert np.allclose(made[0].matrix[:, 2], elastix[0].matrix[:, 2], atol=0.5)
        assert job.write(made).ok


def test_spomialign_proposes_transforms_without_writing() -> None:

    from langslice.engines._spomialign.matching import weights_missing

    if weights_missing():
        pytest.skip("SPOmiAlign's RoMa weights are not downloaded")
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        before = job.section(SECTION).affine
        made = engines.spomialign([job.section(SECTION), job.section("s1.png")])
        assert len(made) + len(made.failed) == 2
        assert job.section(SECTION).affine == before
        assert all(proposal.transform is not None for proposal in made)
        with pytest.raises(Exception, match="both"):
            engines.spomialign(job.section(SECTION), fit="both")


def test_stalign_proposes_a_deformation_without_writing() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        made = engines.stalign(job.section(SECTION), iterations=20)
        assert len(made) == 1 and not made.failed
        assert made[0].deformation is not None
        assert job.section(SECTION).deformation is None
        unplaced = engines.stalign(job.section("s1.png"), iterations=20)
        assert len(unplaced) + len(unplaced.failed) == 1


def test_stalign_both_proposes_the_whole_map_and_refuses_a_bent_section() -> None:
    with synthetic_job(positions=POSITIONS) as job:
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
    ends = transform(np.linalg.inv(orientation(record)), fractions) * np.array([gw, gh]) - 0.5
    reached = np.array([proposal.map[round(y), round(x)] for x, y in ends])
    wanted = np.array([pair.atlas_native_xy for pair in pairs])
    return np.linalg.norm(reached - wanted, axis=1)


def test_stalign_landmarks_pull_each_pair_together() -> None:
    ends = [((100.0, 100.0), (112.0, 108.0)), ((200.0, 120.0), (212.0, 128.0))]
    ends.append(((150.0, 200.0), (162.0, 208.0)))
    with synthetic_job(positions=POSITIONS) as job:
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


def test_emlddmm_proposes_each_sections_cut_of_one_warp_without_writing() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm(held, slot_um=50.0, iterations=4)
        assert sorted(proposal.id for proposal in made) == sorted(POSITIONS)
        assert not made.failed
        assert all(proposal.deformation is not None for proposal in made)
        assert all(job.section(name).deformation is None for name in POSITIONS)


def test_emlddmm_proposes_slice_motions_as_transforms_and_both_as_deformations() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        held = [job.section(name) for name in POSITIONS]
        moved = engines.emlddmm(held, slot_um=50.0, iterations=4, fit="transform")
        assert sorted(proposal.id for proposal in moved) == sorted(POSITIONS)
        assert all(proposal.deformation is None for proposal in moved)
        assert job.write(moved).ok
        both = engines.emlddmm(held, slot_um=50.0, iterations=4, fit="both")
        assert sorted(proposal.id for proposal in both) == sorted(POSITIONS)
        assert all(proposal.deformation is not None for proposal in both)
        assert job.write(both).ok


def test_stalign_plane_proposes_each_sections_plane_and_its_position_is_written() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        held = [job.section(name) for name in POSITIONS]
        made = engines.stalign_plane(held)
        named = [proposal.id for proposal in made] + [miss.section for miss in made.failed]
        assert made and sorted(named) == sorted(POSITIONS), made.failed
        assert all(proposal.position_mm == proposal.at_position_mm for proposal in made)
        assert all(proposal.at_angles is not None for proposal in made)
        assert [job.section(name).position_mm for name in POSITIONS] == list(POSITIONS.values())
        tilted = [p for p in made if not np.allclose(p.at_angles, (0.0, 0.0))]
        if tilted:
            refused = job.write(tilted)
            assert {row["error"] for row in refused.failed()} == {"PRECONDITION"}
        positions = [job.section(p.id).placed_at(p.at_position_mm) for p in made]
        written = job.write(positions)
        assert written.ok and all(row["status"] == "ok" for row in written.rows), written


def test_emlddmm_plane_proposes_one_pair_of_angles_for_the_stack() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm_plane(held, slot_um=50.0, iterations=4)
        assert sorted(proposal.id for proposal in made) == sorted(POSITIONS), made.failed
        assert len({proposal.at_angles for proposal in made}) == 1
        assert all(proposal.position_mm == proposal.at_position_mm for proposal in made)
        assert [job.section(name).position_mm for name in POSITIONS] == list(POSITIONS.values())


def test_a_deformation_made_at_a_new_plane_moves_the_section_in_the_same_write() -> None:
    with synthetic_job(positions=POSITIONS) as job:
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
        assert job.write([tilted]).rows[0]["error"] in ("STALE_INPUT", "PRECONDITION")


def test_a_section_placed_in_the_atlas_lands_back_on_its_own_pixels() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        plane = job.atlas.planes(POSITIONS[SECTION])
        xy = np.array([[3.0, 4.0], [40.5, 12.25], [0.0, 0.0]])
        back, off = plane.onto_plane(plane.points_um(xy))
        assert np.allclose(back, xy) and np.allclose(off, 0.0)


def test_stalign_3d_answers_for_every_section_and_a_made_fit_writes_whole() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        held = [job.section(name) for name in POSITIONS]
        made = engines.stalign_3d(held, iterations=0)
        named = [proposal.id for proposal in made] + [miss.section for miss in made.failed]
        assert sorted(named) == sorted(POSITIONS)
        assert all(miss.refusal.code == "FIT_FAILED" for miss in made.failed)
        for proposal in made:
            assert proposal.deformation is not None and proposal.at_angles is not None
            written = job.write([proposal])
            assert written.ok and written.rows[0]["status"] == "ok", written


def test_emlddmm_lets_the_warp_bend_out_of_plane_and_report_it() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm(held, slot_um=50.0, iterations=4, out_of_plane=True)
        assert sorted(proposal.id for proposal in made) == sorted(POSITIONS), made.failed
        assert job.write(made).ok


def test_emlddmm_free_plane_finds_the_plane_and_the_warp_in_one_write() -> None:
    with synthetic_job(positions=POSITIONS) as job:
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
        with pytest.raises(Refused) as refused:
            engines.emlddmm(held, slot_um=50.0, iterations=4, plane="free")
        assert refused.value.code == RefusalCode.BAD_ARGUMENT


def test_a_saved_batch_loads_in_a_later_script_and_still_refuses_when_stale(
    tmp_path: Path,
) -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        made = engines.elastix([job.section(SECTION), job.section("s1.png")])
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
