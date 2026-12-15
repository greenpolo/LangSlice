"""A filename names a section within one job: an engine call and a write
refuse sections and proposals of two jobs, the first step toward a script
that registers several brains."""

from __future__ import annotations

import pytest

from langslice import engines
from langslice.core.refusal import RefusalCode, RefusedError
from tests.registration_calls import elastix
from tests.synthetic_job import POSITIONS, synthetic_job

pytestmark = pytest.mark.slow

SECTION = "s0.png"


def test_an_engine_call_and_a_write_refuse_a_second_jobs_sections() -> None:
    with synthetic_job(positions=POSITIONS) as first, synthetic_job(positions=POSITIONS) as second:
        with pytest.raises(RefusedError) as mixed:
            elastix([first.section(SECTION), second.section(SECTION)])
        assert mixed.value.code == RefusalCode.BAD_ARGUMENT
        for engine in (engines.stalign, engines.spomialign):
            with pytest.raises(RefusedError) as other:
                engine([first.section(SECTION), second.section(SECTION)])
            assert other.value.code == RefusalCode.BAD_ARGUMENT, engine.__name__
        with pytest.raises(RefusedError) as foreign:
            first.write([second.section(SECTION).placed_at(0.12)])
        assert foreign.value.code == RefusalCode.BAD_ARGUMENT
        assert first.write([first.section(SECTION).placed_at(0.12)]).ok


def test_an_engine_call_with_no_section_or_a_name_instead_of_a_section_is_refused() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        for wrong in ([], SECTION, [SECTION], [job.section(SECTION), SECTION]):
            with pytest.raises(RefusedError) as refused:
                engines.register(wrong, engines.ElastixAffineRegistration())
            assert refused.value.code == RefusalCode.BAD_ARGUMENT, wrong
