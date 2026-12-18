"""The machine's slots: a task holds as many cores as it keeps busy, the
tasks of every process together hold the cores once over, and work handed on
from inside a turn (to a worker process, a thread, the engine service) runs
in that turn instead of waiting on itself."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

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


def fake_cuda(free_gib: list[float]) -> Any:
    """A torch whose one GPU of 16 GiB has ``free_gib[0]`` free and nothing cached."""
    import types

    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        empty_cache=lambda: None,
        mem_get_info=lambda device: (int(free_gib[0] * machine.GIB), 16 * machine.GIB),
        memory_reserved=lambda device: 0,
        memory_allocated=lambda device: 0,
    )
    return types.SimpleNamespace(cuda=cuda)


def test_a_gpu_turn_waits_for_memory_while_another_process_holds_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys
    from dataclasses import replace

    from filelock import FileLock

    monkeypatch.setenv(slots.FOLDER_VARIABLE, str(tmp_path))
    monkeypatch.setenv(slots.GPU_SLOTS_VARIABLE, "2")
    monkeypatch.setattr(slots, "GPU_MEMORY", replace(slots.GPU_MEMORY, poll_s=0.02))
    free = [1.0]
    monkeypatch.setitem(sys.modules, "torch", fake_cuda(free))
    with slots.gpu_turn("cuda") as alone:
        assert alone.waited_s < 0.2
    other = FileLock(str(tmp_path / "gpu.1.lock"), thread_local=False)
    other.acquire()
    threading.Timer(0.3, lambda: free.__setitem__(0, 8.0)).start()
    with slots.gpu_turn("cuda") as waited:
        assert waited.waited_s >= 0.25
    other.release()


def test_a_fit_takes_its_share_or_what_the_card_has_free(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    free = [12.0]
    monkeypatch.setitem(sys.modules, "torch", fake_cuda(free))
    assert slots.fit_bytes("cuda") == int(slots.GIB_PER_GPU_FIT * machine.GIB)
    free[0] = 1.0
    assert slots.fit_bytes("cuda") == int((1.0 - slots.GPU_MEMORY.spare_gib) * machine.GIB)
    assert slots.fit_bytes("cpu") == int(slots.GIB_PER_GPU_FIT * machine.GIB)


def test_a_gpu_slot_is_a_fit_and_what_its_process_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(slots.GPU_SLOTS_VARIABLE, raising=False)
    monkeypatch.setattr(slots, "gpu_memory_gib", lambda: 15.9)
    assert slots.gpu_slots() == 4
    monkeypatch.setattr(slots, "gpu_memory_gib", lambda: 2.0)
    assert slots.gpu_slots() == 1
