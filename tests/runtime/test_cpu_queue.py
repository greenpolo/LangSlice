"""The machine's CPU queue: a task holds as many cores as it keeps busy, the
tasks of every process together hold the cores once over, and work handed on
from inside a turn runs in that turn instead of waiting on itself."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from langslice.runtime import cores, machine
from langslice.runtime.pool import WorkerPool


@pytest.fixture
def four_cores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A machine of four cores whose queue lives in a folder of this test."""
    monkeypatch.setenv(machine.CORES_VARIABLE, "4")
    monkeypatch.setenv(cores.FOLDER_VARIABLE, str(tmp_path / "cpu"))
    return tmp_path / "cpu"


def test_a_turn_waits_until_the_cores_it_needs_are_free(four_cores: Path) -> None:
    released = threading.Event()
    holding = threading.Event()

    def hold_three() -> None:
        with cores.cpu_turn(3) as turn:
            assert turn.cores == 3
            holding.set()
            released.wait(30)
            time.sleep(0.3)

    holder = threading.Thread(target=hold_three)
    holder.start()
    holding.wait(30)
    with cores.cpu_turn(1) as small:
        assert small.waited_s < 0.3
    released.set()
    with cores.cpu_turn(2) as second:
        assert second.waited_s >= 0.2
    holder.join()
    with cores.cpu_turn(99) as everything:
        assert everything.cores == 4


def test_a_turn_inside_a_turn_takes_nothing(four_cores: Path) -> None:
    with cores.cpu_turn(4):
        assert cores.holding_cores()
        with cores.cpu_turn(4) as inner:
            assert inner.cores == 0
    assert not cores.holding_cores()


def test_a_pool_task_handed_on_from_a_turn_runs_in_it(
    four_cores: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(machine.CORES_VARIABLE, "1")
    with WorkerPool(1, threads_each=1) as pool:
        assert pool.submit(abs, -2).result(timeout=60) == 2
        with cores.cpu_turn(1):
            assert pool.submit(os.getpid).result(timeout=60) != os.getpid()
