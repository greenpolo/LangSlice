"""A filename names a section within one job: an engine call and a write
refuse sections and proposals of two jobs, the first step toward a script
that registers several brains."""

from __future__ import annotations

import pytest

from langslice import engines
from langslice.core.refusal import RefusalCode, Refused
from tests.synthetic_job import POSITIONS, synthetic_job

SECTION = "s0.png"


def test_an_engine_call_and_a_write_refuse_a_second_jobs_sections() -> None:
    with synthetic_job(positions=POSITIONS) as first, synthetic_job(positions=POSITIONS) as second:
        with pytest.raises(Refused) as mixed:
            engines.elastix([first.section(SECTION), second.section(SECTION)])
        assert mixed.value.code == RefusalCode.BAD_ARGUMENT
        with pytest.raises(Refused) as foreign:
            first.write([second.section(SECTION).placed_at(0.12)])
        assert foreign.value.code == RefusalCode.BAD_ARGUMENT
        assert first.write([first.section(SECTION).placed_at(0.12)]).ok
