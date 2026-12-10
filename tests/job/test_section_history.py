"""A section's history is the list of registrations written to it: writing an
entry puts it back, and undoing one section leaves every other alone."""

from __future__ import annotations

import pytest

from langslice.core.refusal import RefusalCode, Refused
from tests.synthetic_job import POSITIONS, synthetic_job

SECTION, OTHER = "s0.png", "s1.png"


def test_writing_a_history_entry_puts_that_registration_back() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
        first = job.section(SECTION).affine
        moved = job.section(SECTION).adjusted(shift_mm=(0.2, 0.0))
        assert job.write([moved]).ok
        entries = job.section(SECTION).history
        assert [e.held for e in entries][-1] and len(entries) >= 2
        back = next(e for e in entries if e.by == "elastix_affine")
        result = job.write([back])
        assert result.ok and result.written == [SECTION]
        assert job.section(SECTION).affine == first


def test_undoing_one_section_leaves_the_others() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION, OTHER])["status"] == "ok"
        before = job.section(SECTION).affine
        assert job.write([job.section(SECTION).adjusted(shift_mm=(0.2, 0.0))]).ok
        assert job.write([job.section(OTHER).adjusted(shift_mm=(0.1, 0.0))]).ok
        other = job.section(OTHER).affine
        assert job.section(SECTION).undo().written == [SECTION]
        assert job.section(SECTION).affine == before
        assert job.section(OTHER).affine == other


def test_a_section_with_one_registration_has_nothing_to_undo() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        with pytest.raises(Refused) as raised:
            job.section("s2.png").undo()
        assert raised.value.code == RefusalCode.NOT_FOUND


def test_a_refused_write_leaves_the_history_entry_it_came_with_unwritten() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
        assert job.write([job.section(SECTION).adjusted(shift_mm=(0.2, 0.0))]).ok
        held = job.section(SECTION).affine
        back = next(e for e in job.section(SECTION).history if e.by == "elastix_affine")
        steps = len(job.section(SECTION).history)
        placed = job.section(OTHER).placed_at(job.section(OTHER).position_mm + 0.1)
        result = job.write([back, placed], angles=(2.0, 0.0))
        assert not result.ok and result.error == RefusalCode.BAD_ARGUMENT
        assert result.written == []
        assert job.section(SECTION).affine == held
        assert len(job.section(SECTION).history) == steps


def test_the_held_entry_with_every_position_and_angles_writes_the_positions() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
        held = next(e for e in job.section(SECTION).history if e.held)
        placed = [s.placed_at(s.position_mm + 0.05) for s in job.sections]
        result = job.write([held, *placed], angles=(1.0, 0.0))
        assert result.ok, result.message
        assert set(result.written) >= {s.id for s in job.sections}
