"""The machine's slots: a task holds as many cores as it keeps busy, the
tasks of every process together hold the cores once over, and work handed on
from inside a turn (to a worker process, a thread, the engine service) runs
in that turn instead of waiting on itself."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from langslice.runtime import executor, machine, slots


@pytest.fixture
def four_cores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A machine of four cores whose slots live in a folder of this test."""
    monkeypatch.setenv(machine.CORES_VARIABLE, "4")
    monkeypatch.setenv(slots.FOLDER_VARIABLE, str(tmp_path / "slots"))
    return tmp_path / "slots"


def test_a_turn_waits_until_the_cores_it_needs_are_free(four_cores: Path) -> None:
    released = threading.Event()
    holding = threading.Event()

    def hold_three() -> None:
        with slots.turn("cpu", 3) as turn:
            assert turn.slots == 3
            holding.set()
            released.wait(30)
            time.sleep(0.3)

    holder = threading.Thread(target=hold_three)
    holder.start()
    holding.wait(30)
    with slots.turn("cpu", 1) as small:
        assert small.waited_s < 0.3
    released.set()
    with slots.turn("cpu", 2) as second:
        assert second.waited_s >= 0.2
    holder.join()
    with slots.turn("cpu", 99) as everything:
        assert everything.slots == 4


def test_a_turn_inside_a_turn_takes_nothing(four_cores: Path) -> None:
    with slots.turn("cpu", 4):
        assert slots.held() == {"cpu"}
        with slots.turn("cpu", 4) as inner:
            assert inner.slots == 0
        with slots.gpu_turn("cpu") as off_the_gpu:
            assert off_the_gpu.slots == 0
    assert not slots.held()


def test_a_worker_task_handed_on_from_a_turn_runs_in_it(
    four_cores: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(machine.CORES_VARIABLE, "1")
    with executor.WorkerPool(1) as pool:
        assert pool.submit(abs, -2).result(timeout=60) == 2
        with slots.turn("cpu", 1):
            assert pool.submit(os.getpid).result(timeout=60) != os.getpid()
        assert pool.submit(slots.held).result(timeout=60) == {"cpu"}


def test_items_on_threads_each_take_their_cost_and_keep_the_callers_context(
    four_cores: Path,
) -> None:
    def taken(item: int) -> tuple[int, frozenset[slots.Resource]]:
        return item, slots.held()

    found = executor.map(taken, range(6), cost=executor.Cost(cpu=2))
    assert found == [(item, frozenset({"cpu"})) for item in range(6)]
    assert executor.map(abs, [-1, -2], cost=executor.Cost(cpu=0)) == [1, 2]
    assert executor.workers_for(6, executor.Cost(cpu=2)) == 2


def test_a_task_runs_here_in_its_turns_when_the_service_is_off(four_cores: Path) -> None:
    assert executor.run(slots.held, cost=executor.Cost(cpu=1)) == {"cpu"}
    assert executor.run(slots.held, cost=executor.Cost(cpu=0)) == frozenset()


def test_gpu_turn_releases_cached_memory_when_it_ends(tmp_path, monkeypatch) -> None:
    import sys
    import types
    from unittest import mock

    monkeypatch.setenv(slots.FOLDER_VARIABLE, str(tmp_path))
    monkeypatch.setenv(slots.GPU_SLOTS_VARIABLE, "2")
    emptied = mock.Mock()
    cuda = types.SimpleNamespace(
        is_available=lambda: True, is_initialized=lambda: True, empty_cache=emptied
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    with slots.gpu_turn("cuda"):
        with slots.gpu_turn("cuda"):
            pass
        assert emptied.call_count == 0
    assert emptied.call_count == 1
    with slots.gpu_turn("cpu"):
        pass
    assert emptied.call_count == 1
