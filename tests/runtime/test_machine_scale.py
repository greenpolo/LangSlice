"""Caches and thread pools grow with the machine: by this process's share of the
memory and the GPU's memory, and by cores, never below the base."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import pytest

from langslice.runtime import machine


@pytest.fixture
def alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """This process the only cache sharer, in a folder of this test."""
    monkeypatch.setenv(machine.SHARERS_FOLDER_VARIABLE, str(tmp_path / "sharers"))
    monkeypatch.setattr(machine, "_JOINED", [])
    machine.forget_sharers()
    machine.machine_memory_gib.cache_clear()
    machine.gpu_memory_gib.cache_clear()
    yield tmp_path / "sharers"
    machine.forget_sharers()
    machine.machine_memory_gib.cache_clear()
    machine.gpu_memory_gib.cache_clear()


def test_memory_steps_scale_the_base_and_never_shrink_it(alone: Path) -> None:
    for gib, scaled in ((128.0, 32), (8.0, 8), (4096.0, 8 * machine.SCALE.max_steps)):
        machine.machine_memory_gib.cache_clear()
        with mock.patch.object(machine, "memory_gib", return_value=gib):
            assert machine.memory_scaled(8) == scaled


def test_a_share_of_memory_is_of_this_process_share_and_of_a_stated_size_when_unknown(
    alone: Path,
) -> None:
    with mock.patch.object(machine, "memory_gib", return_value=8.0):
        assert machine.memory_share_bytes(0.5) == 4 * machine.GIB
        assert machine.memory_share_bytes(0.0625) == machine.GIB // 2
    machine.machine_memory_gib.cache_clear()
    with mock.patch.object(machine, "memory_gib", return_value=None):
        assert machine.memory_share_bytes(0.5) == int(machine.SCALE.unknown_gib * machine.GIB / 2)


def test_gpu_steps_and_io_threads_follow_the_hardware(alone: Path) -> None:
    with mock.patch.object(machine, "first_gpu", return_value=("GPU", 32.0)):
        assert machine.gpu_scaled(3) == 6
    machine.gpu_memory_gib.cache_clear()
    with mock.patch.object(machine, "first_gpu", return_value=(None, 0.0)):
        assert machine.gpu_scaled(3) == 3
    with mock.patch.dict("os.environ", {machine.CORES_VARIABLE: "64"}):
        assert machine.io_threads() == machine.SCALE.max_io_threads
    with mock.patch.dict("os.environ", {machine.CORES_VARIABLE: "4"}):
        assert machine.io_threads() == 4


def test_live_sharers_split_the_memory_and_ended_ones_are_forgotten(alone: Path) -> None:
    ended = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        capture_output=True,
        text=True,
        check=True,
    )
    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        alone.mkdir(parents=True, exist_ok=True)
        (alone / ended.stdout.strip()).touch()
        (alone / str(live.pid)).touch()
        with mock.patch.object(machine, "memory_gib", return_value=128.0):
            assert machine.sharers() == 2
            assert machine.memory_scaled(8) == 16
            assert machine.memory_share_bytes(0.5) == 32 * machine.GIB
        assert sorted(p.name for p in alone.iterdir()) == sorted([str(os.getpid()), str(live.pid)])
    finally:
        live.kill()
        live.wait()
    machine.forget_sharers()
    assert machine.sharers() == 1
