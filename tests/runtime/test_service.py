"""The engine service: one per machine however many callers reach it at once, a fresh one after
a task loses CUDA, and used by a process whose library copy is the release's but not by one
whose copy is edited."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
import pytest

from langslice.job.library_copy import make_copy
from langslice.runtime import executor
from langslice.runtime.processes import LIBRARY_VARIABLE, build, child_environment


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The service switched on, its files in a folder of this test; killed after."""
    folder = tmp_path / "service"
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "on")
    monkeypatch.setenv(executor.FOLDER_VARIABLE, str(folder))
    monkeypatch.setenv("LANGSLICE_SLOTS_FOLDER", str(tmp_path / "slots"))
    monkeypatch.setattr(executor, "_FAILED_AT", [])
    yield folder
    for address in folder.glob("address-*.json"):
        with contextlib.suppress(psutil.NoSuchProcess):
            psutil.Process(json.loads(address.read_text(encoding="utf-8"))["pid"]).kill()


def _service_pid(folder: Path) -> int:
    (address,) = folder.glob("address-*.json")
    return int(json.loads(address.read_text(encoding="utf-8"))["pid"])


def _ended(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_thirty_callers_run_in_one_service(service: Path) -> None:
    with ThreadPoolExecutor(30) as pool:
        found = list(pool.map(lambda _: executor.run(os.getpid), range(30)))
    assert found == [_service_pid(service)] * 30 and found[0] != os.getpid()


@pytest.mark.parametrize(
    ("error", "lost"),
    [
        (RuntimeError("CUDA error: an illegal instruction was encountered"), True),
        (type("AcceleratorError", (RuntimeError,), {})("an illegal memory access"), True),
        (RuntimeError("CUDA error: out of memory"), False),
        (ValueError("a section without a transform"), False),
    ],
)
def test_only_errors_that_poison_the_context_count_as_lost(error: Exception, lost: bool) -> None:
    assert executor.gpu_context_lost(error) is lost


def test_the_service_ends_after_a_lost_gpu_and_the_next_task_starts_a_new_one(
    service: Path,
) -> None:
    first = executor.run(os.getpid)
    lost = "raise RuntimeError('CUDA error: an illegal instruction was encountered')"
    with pytest.raises(RuntimeError, match="illegal instruction"):
        executor.run(functools.partial(exec, lost))
    deadline = time.monotonic() + 30.0
    while not _ended(first) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert _ended(first)
    assert executor.run(os.getpid) not in (first, os.getpid())


def test_a_copy_like_the_release_uses_the_service_and_an_edited_one_runs_here(
    service: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = make_copy(tmp_path / "agent")
    monkeypatch.setenv(LIBRARY_VARIABLE, str(copy.parent))
    assert executor.run(os.getpid) == _service_pid(service) != os.getpid()
    edited = copy / "engines" / "fireants.py"
    edited.write_text(f"{edited.read_text(encoding='utf-8')}\nEDITED = True\n", encoding="utf-8")
    assert executor.run(os.getpid) == os.getpid()
    assert executor.service_gpu() is None


def test_a_process_running_a_copy_finds_the_releases_service(tmp_path: Path) -> None:
    copy = make_copy(tmp_path / "agent")
    found = subprocess.run(
        [sys.executable, "-c", "from langslice.runtime.processes import build; print(build())"],
        capture_output=True,
        text=True,
        env=child_environment({LIBRARY_VARIABLE: str(copy.parent)}),
        check=True,
    )
    assert found.stdout.strip() == build()
