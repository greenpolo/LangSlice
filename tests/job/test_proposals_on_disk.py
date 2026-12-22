"""While the machine is short of memory, a deformation proposal's arrays lie in temporary files,
and nothing it answers or writes changes.
"""

from __future__ import annotations

import mmap
from pathlib import Path

import numpy as np
import pytest

from langslice.job import proposal as proposal_module
from langslice.job.proposals import Proposals
from langslice.runtime import mapped
from tests.slab_job import POSITIONS, place_affine, slab_job

FIRST, SECOND, _THIRD = POSITIONS


def _in_a_file(array: np.ndarray | None) -> bool:
    held: object = array
    while isinstance(held, np.ndarray):
        held = held.base
    return isinstance(held, mmap.mmap)


@pytest.fixture
def short_of_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mapped, "SHORT", type(mapped.SHORT)(least_bytes=1))
    monkeypatch.setattr(proposal_module, "memory_is_short", lambda: True)


@pytest.mark.usefixtures("short_of_memory")
def test_a_proposal_held_on_disk_answers_and_writes_the_same(tmp_path: Path) -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST, SECOND])
        given = {name: job.section(name).native_xy() + 0.7 for name in (FIRST, SECOND)}
        made = Proposals(
            tuple(job.section(name).deformation_from(xy) for name, xy in given.items())
        )
        made.save(tmp_path / "kept.pkl")
        for batch in (made, Proposals.load(tmp_path / "kept.pkl", job)):
            for held in batch:
                record = held.stored.warp.record
                fields = (record.field_mm, record.inverse_field_mm, record.labels)
                assert all(map(_in_a_file, (held.native_xy_held, record.footprint, *fields)))
                assert np.array_equal(held.map, given[held.id])
        assert job.write(made).ok
        for held in made:
            assert _in_a_file(held.stored.warp.record.field_mm)
            assert np.allclose(job.section(held.id).native_xy(), given[held.id], atol=0.05)


def test_an_array_stays_in_memory_when_the_disk_is_full(monkeypatch: pytest.MonkeyPatch) -> None:
    array = np.zeros(mapped.SHORT.least_bytes, np.uint8)
    assert _in_a_file(mapped.on_disk(array))
    monkeypatch.setattr(mapped, "SHORT", type(mapped.SHORT)(disk_times=1 << 60))
    assert mapped.on_disk(array) is array


@pytest.mark.parametrize(("free", "short"), [(1.9, True), (2.1, False), (None, False)])
def test_memory_is_short_below_a_quarter_free(
    monkeypatch: pytest.MonkeyPatch, free: float | None, short: bool
) -> None:
    monkeypatch.setattr(mapped, "free_memory_gib", lambda: free)
    monkeypatch.setattr(mapped, "memory_gib", lambda: 8.0)
    assert mapped.memory_is_short() is short
