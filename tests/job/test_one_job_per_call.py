"""A filename names a section within one job: an engine call and a write
refuse sections and registrations of two jobs, the first step toward a script
that registers several brains."""

from __future__ import annotations

import pytest

from langslice import engines
from langslice.core.refusal import RefusedError
from tests.registration_calls import elastix
from tests.slab_job import POSITIONS, slab_job

SECTION = "s0.png"


def test_an_engine_call_and_a_write_refuse_a_second_jobs_sections() -> None:
    with slab_job(positions=POSITIONS) as first, slab_job(positions=POSITIONS) as second:
        with pytest.raises(RefusedError, match="call the engine once per job"):
            elastix([first.section(SECTION), second.section(SECTION)])
        with pytest.raises(RefusedError, match="call the engine once per job"):
            engines.spomialign([first.section(SECTION), second.section(SECTION)])
        with pytest.raises(RefusedError, match="registrations of another job's sections"):
            first.write([second.section(SECTION).placed_at(0.12)])
        assert first.write([first.section(SECTION).placed_at(0.12)]).ok


def test_an_engine_call_with_no_section_or_a_name_instead_of_a_section_is_refused() -> None:
    with slab_job(positions=POSITIONS) as job:
        for wrong in ([], SECTION, [SECTION], [job.section(SECTION), SECTION]):
            with pytest.raises(RefusedError, match="sections is a Section or a list"):
                engines.register(wrong, engines.ElastixAffineRegistration())
