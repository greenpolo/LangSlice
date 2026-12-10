"""``langslice.engines``: the engines as library calls over several sections and
candidate planes, returning proposals that nothing writes until the script
chooses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from langslice import engines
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


def test_emlddmm_proposes_each_sections_cut_of_one_warp_without_writing() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm(held, slot_um=50.0, iterations=4)
        assert sorted(proposal.id for proposal in made) == sorted(POSITIONS)
        assert not made.failed
        assert all(proposal.deformation is not None for proposal in made)
        assert all(job.section(name).deformation is None for name in POSITIONS)


def test_stalign_plane_proposes_each_sections_plane_and_writes_it_whole() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        held = [job.section(name) for name in POSITIONS]
        made = engines.stalign_plane(held)
        named = [proposal.id for proposal in made] + [miss.section for miss in made.failed]
        assert made and sorted(named) == sorted(POSITIONS), made.failed
        assert all(proposal.position_mm == proposal.at_position_mm for proposal in made)
        assert all(proposal.at_angles is not None for proposal in made)
        assert [job.section(name).position_mm for name in POSITIONS] == list(POSITIONS.values())
        written = job.write(made)
        assert written.ok and all(row["status"] == "ok" for row in written.rows), written


def test_emlddmm_plane_proposes_one_pair_of_angles_for_the_stack() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        held = [job.section(name) for name in POSITIONS]
        made = engines.emlddmm_plane(held, slot_um=50.0, iterations=4)
        assert sorted(proposal.id for proposal in made) == sorted(POSITIONS), made.failed
        assert len({proposal.at_angles for proposal in made}) == 1
        assert all(proposal.position_mm == proposal.at_position_mm for proposal in made)
        assert [job.section(name).position_mm for name in POSITIONS] == list(POSITIONS.values())


def test_a_saved_batch_loads_in_a_later_script_and_still_refuses_when_stale(
    tmp_path: Path,
) -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        made = engines.elastix([job.section(SECTION), job.section("s1.png")])
        saved = made.save(tmp_path / "batch.pkl")
        back = Proposals.load(saved, job)
        assert [p.id for p in back] == [p.id for p in made]
        assert back[0].transform == made[0].transform
        assert back[0].picture() is not None
        assert job.write([job.section("s1.png").adjusted(shift_mm=(0.1, 0.0))]).ok
        result = job.write(list(back))
        assert result.rows[0]["status"] == "ok"
        assert result.rows[1]["error"] == "STALE_INPUT"
