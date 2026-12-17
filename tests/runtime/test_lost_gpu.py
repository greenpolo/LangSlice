"""A task that leaves CUDA unusable ends the engine service, so the next task starts a fresh one."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import time
from pathlib import Path

import psutil
import pytest

from langslice.runtime import executor

LOST = "raise RuntimeError('CUDA error: an illegal instruction was encountered')"


class AcceleratorError(RuntimeError):
    """torch's name for a CUDA error since torch 2.8."""


@pytest.mark.parametrize(
    ("error", "lost"),
    [
        (RuntimeError("CUDA error: an illegal instruction was encountered"), True),
        (AcceleratorError("an illegal memory access was encountered"), True),
        (RuntimeError("CUDA error: out of memory"), False),
        (AcceleratorError("CUDA out of memory. Tried to allocate 2.00 GiB"), False),
        (ValueError("CUDA error is not in this one's type"), True),
        (ValueError("a section without a transform"), False),
    ],
)
def test_only_errors_that_poison_the_context_count_as_lost(error: Exception, lost: bool) -> None:
    assert executor.gpu_context_lost(error) is lost


def _service_pids(folder: Path) -> list[int]:
    return [
        json.loads(found.read_text(encoding="utf-8"))["pid"]
        for found in folder.glob("address-*.json")
    ]


def _running(pid: int) -> bool:
    """Whether *pid* is a live process: a service that ended but that this test process started
    and has not reaped stays a zombie on Linux, which ``psutil.pid_exists`` still counts."""
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def test_the_service_ends_after_a_lost_gpu_and_the_next_task_runs_in_a_new_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(executor.FOLDER_VARIABLE, str(tmp_path))
    monkeypatch.setenv("LANGSLICE_SLOTS_FOLDER", str(tmp_path / "slots"))
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "on")
    started: list[int] = []
    try:
        first = executor.run(os.getpid)
        started.append(first)
        with pytest.raises(RuntimeError, match="illegal instruction"):
            executor.run(functools.partial(exec, LOST))
        deadline = time.monotonic() + 30.0
        while _running(first) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert not _running(first)
        second = executor.run(os.getpid)
        started.append(second)
        assert second not in (first, os.getpid())
    finally:
        for pid in started + _service_pids(tmp_path):
            with contextlib.suppress(psutil.NoSuchProcess):
                psutil.Process(pid).kill()
