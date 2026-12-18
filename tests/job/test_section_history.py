"""A section's history is the list of registrations written to it: writing an
entry puts it back, and undoing one section leaves every other alone."""

from __future__ import annotations

import pytest

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.steps.history import Row, guessed_maker
from tests.slab_job import POSITIONS, fit_affine, place_affine, slab_job

SECTION, OTHER = "s0.png", "s1.png"


def test_writing_a_history_entry_puts_that_registration_back() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        first = job.section(SECTION).affine
        moved = job.section(SECTION).adjusted(shift_mm=(0.2, 0.0))
        assert job.write([moved]).ok
        entries = job.section(SECTION).history
        assert [e.held for e in entries][-1] and len(entries) >= 2
        back = entries[-2]
        result = job.write([back])
        assert result.ok and result.written == [SECTION]
        assert job.section(SECTION).affine == first


def test_undoing_one_section_leaves_the_others() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION, OTHER])
        before = job.section(SECTION).affine
        assert job.write([job.section(SECTION).adjusted(shift_mm=(0.2, 0.0))]).ok
        assert job.write([job.section(OTHER).adjusted(shift_mm=(0.1, 0.0))]).ok
        other = job.section(OTHER).affine
        assert job.section(SECTION).undo().written == [SECTION]
        assert job.section(SECTION).affine == before
        assert job.section(OTHER).affine == other


def test_a_section_with_one_registration_has_nothing_to_undo() -> None:
    with slab_job(positions=POSITIONS) as job:
        with pytest.raises(RefusedError) as raised:
            job.section("s2.png").undo()
        assert raised.value.code == RefusalCode.NOT_FOUND


@pytest.mark.slow
def test_a_refused_write_leaves_the_history_entry_it_came_with_unwritten() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        assert job.write([job.section(SECTION).adjusted(shift_mm=(0.2, 0.0))]).ok
        held = job.section(SECTION).affine
        back = job.section(SECTION).history[-2]
        steps = len(job.section(SECTION).history)
        placed = job.section(OTHER).placed_at(job.section(OTHER).position_mm + 0.1)
        result = job.write([back, placed], angles=(2.0, 0.0))
        assert not result.ok and result.error == RefusalCode.BAD_ARGUMENT
        assert result.written == []
        assert job.section(SECTION).affine == held
        assert len(job.section(SECTION).history) == steps


def test_the_held_entry_with_every_position_and_angles_writes_the_positions() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        held = next(e for e in job.section(SECTION).history if e.held)
        placed = [s.placed_at(s.position_mm + 0.05) for s in job.sections]
        result = job.write([held, *placed], angles=(1.0, 0.0))
        assert result.ok, result.message
        assert set(result.written) >= {s.id for s in job.sections}


def test_a_registration_names_only_engines_this_langslice_has() -> None:
    def maker(**fields: object) -> str:
        row = Row.read({"seq": 1, "step": 1, "by": "host", "id": "s1.png", **fields})
        assert row is not None
        return guessed_maker(row)

    params = [1, 0, 0, 0, 1, 0]
    assert maker(transform={"kind": "interactive", "params": params}) == "supplied"
    assert maker(transform={"kind": "elastix", "params": params}) == "elastix_affine"
