"""What is written is what was looked at: a candidate's plane goes with it, a
search's answers carry the sections as it read them, ok means every row, and
a saved batch keeps its job."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from langslice import Registrations
from langslice.core.atlas.planes import SlicePlane
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import stackfit
from tests.registration_calls import elastix
from tests.slab_job import POSITIONS, fit_affine, slab_job

pytestmark = pytest.mark.slow

SECTION = "s0.png"


def test_a_candidate_writes_its_plane_its_section_alone_taking_its_angles() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        candidate = elastix(section, at=SlicePlane(0.12))[0]
        assert job.write([candidate]).ok
        assert job.section(SECTION).position_mm == pytest.approx(0.12)
        tilted = job.section(SECTION).transform_from(job.section(SECTION).fixed_to_moving)
        assert job.write([tilted.at(angles=(4.0, 0.0))]).ok
        assert job.section(SECTION).angles == (4.0, 0.0)
        assert job.section("s1.png").angles == (0.0, 0.0)
        clash = job.write(
            [job.section("s1.png").placed_at(0.15).at(angles=(2.0, 0.0))], angles=(0.0, 0.0)
        )
        assert clash.failed()[0]["error"] == RefusalCode.PRECONDITION


def test_a_search_answer_is_stale_after_a_write_during_the_search() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        moved = sections[0].fixed_to_moving.copy()
        moved[:, 2] += [4.0, 0.0]
        assert job.write([sections[0].transform_from(moved)]).ok
        fits = stackfit.fit_at_planes(sections, images, sampler, positions_mm=[0.15])
        written = job.write(fits.registrations())
        assert not written.ok
        assert {row["id"] for row in written.failed()} == {sections[0].id}


def test_a_saved_batch_keeps_its_job(tmp_path: Path) -> None:
    with slab_job(positions=POSITIONS) as first, slab_job(positions=POSITIONS) as second:
        fit_affine(first, [SECTION])
        batch = elastix(first.section(SECTION))
        path = batch.save(tmp_path / "batch.pkl")
        loaded = Registrations.load(path, first)
        assert len(loaded) == 1 and np.allclose(loaded[0].matrix, batch[0].matrix)
        assert loaded[0].id == SECTION and loaded[0].transform == batch[0].transform
        assert not list(tmp_path.glob("*.part"))
        with pytest.raises(RefusedError) as elsewhere:
            Registrations.load(path, second)
        assert elsewhere.value.code == RefusalCode.BAD_ARGUMENT
        assert np.isfinite(batch[0].matrix).all() and batch[0].matrix.shape == (2, 3)
