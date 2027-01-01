"""The machine's slots: a task holds as many cores as it keeps busy, the tasks of every process
together hold the cores once over, work handed on from inside a turn (to a worker process, a
thread, the engine service) runs in that turn, and a GPU turn waits for the card's memory while
another process holds one."""

from __future__ import annotations

import os
import sys
import threading
import time
import types
from pathlib import Path
from unittest import mock

import pytest
from filelock import FileLock

from langslice.runtime import executor, machine, slots


@pytest.fixture
def four_cores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A machine of four cores and two GPU slots whose slots live in a folder of this test."""
    monkeypatch.setenv(machine.CORES_VARIABLE, "4")
    monkeypatch.setenv(slots.GPU_SLOTS_VARIABLE, "2")
    monkeypatch.setenv(slots.FOLDER_VARIABLE, str(tmp_path / "slots"))
    return tmp_path / "slots"


def test_a_turn_waits_until_the_cores_it_needs_are_free(four_cores: Path) -> None:
    released, holding = threading.Event(), threading.Event()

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


def test_work_inside_a_turn_takes_nothing_more(four_cores: Path) -> None:
    with slots.turn("cpu", 4):
        assert slots.held() == {"cpu"}
        with slots.turn("cpu", 4) as inner, slots.gpu_turn("cpu") as off_the_gpu:
            assert inner.slots == off_the_gpu.slots == 0
        with executor.WorkerPool(1) as pool:
            assert pool.call(os.getpid) != os.getpid()
            assert pool.call(slots.held) == {"cpu"}
    assert not slots.held()
    found = executor.parallel_map(
        lambda item: (item, slots.held()), range(6), cost=executor.Cost(2)
    )
    assert found == [(item, frozenset({"cpu"})) for item in range(6)]
    assert executor.run(slots.held, cost=executor.Cost(cpu=1)) == {"cpu"}
    assert executor.run(slots.held, cost=executor.Cost(cpu=0)) == frozenset()
    assert executor.workers_for(6, executor.Cost(cpu=2)) == 2


def fake_torch(free_gib: list[float], emptied: mock.Mock) -> types.SimpleNamespace:
    """A torch whose one GPU of 16 GiB has ``free_gib[0]`` free and nothing cached."""
    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        empty_cache=emptied,
        mem_get_info=lambda _device: (int(free_gib[0] * machine.GIB), 16 * machine.GIB),
        memory_reserved=lambda _device: 0,
        memory_allocated=lambda _device: 0,
    )
    return types.SimpleNamespace(cuda=cuda)


def test_a_gpu_turn_waits_for_memory_held_elsewhere_and_empties_the_cache_after(
    four_cores: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slots, "GPU_MEMORY", slots.GpuMemory(poll_s=0.02))
    free, emptied = [1.0], mock.Mock()
    monkeypatch.setitem(sys.modules, "torch", fake_torch(free, emptied))
    with slots.gpu_turn("cuda") as alone:
        with slots.gpu_turn("cuda"):
            pass
        assert alone.waited_s < 0.2 and emptied.call_count == 0
    assert emptied.call_count == 1
    other = FileLock(str(four_cores / "gpu.1.lock"), thread_local=False)
    other.acquire()
    threading.Timer(0.3, lambda: free.__setitem__(0, 8.0)).start()
    with slots.gpu_turn("cuda") as waited:
        assert waited.waited_s >= 0.25
    other.release()
    assert slots.gpu_room("cuda") == int((8.0 - slots.GPU_MEMORY.spare_gib) * machine.GIB)
    free[0] = 0.25
    assert slots.gpu_room("cuda") == 0 and slots.gpu_room("cpu") is None


def test_a_gpu_slot_is_a_fit_and_what_its_process_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(slots.GPU_SLOTS_VARIABLE, raising=False)
    for gib, count in ((15.9, 4), (2.0, 1)):
        monkeypatch.setattr(slots, "gpu_memory_gib", lambda gib=gib: gib)
        assert slots.gpu_slots() == count
