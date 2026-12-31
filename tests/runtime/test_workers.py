"""LangSlice's worker processes run the tasks they are sent and never the caller's script."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest

from langslice.runtime.executor import WorkerPool
from langslice.runtime.processes import process_alive

UNGUARDED = """
print("script ran")
from functools import partial
from langslice.runtime import executor
with executor.WorkerPool(6) as pool:
    print([pool.call(abs, number) for number in (-1, -2, -3, -4, -5, -6)])
print([executor.run(partial(abs, number), keep="test") for number in (-7, -8)])
"""


def test_an_unguarded_script_runs_once_however_many_workers(tmp_path: Path) -> None:
    script = tmp_path / "unguarded.py"
    script.write_text(UNGUARDED, encoding="utf-8")
    environment = {**os.environ, "LANGSLICE_CPU_CORES": "6"}
    done = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=environment,
        timeout=300,
        check=True,
    )
    assert done.stdout.count("script ran") == 1
    assert "[1, 2, 3, 4, 5, 6]\n[7, 8]" in done.stdout


def test_a_pool_answers_errors_and_unsendable_tasks_alone_and_breaks_when_a_worker_dies() -> None:
    with WorkerPool(2) as pool:
        assert [pool.call(abs, -3), pool.call(abs, 4)] == [3, 4]
        with pytest.raises(ValueError, match="invalid literal"):
            pool.call(int, "not a number")
        with pytest.raises(RuntimeError, match="could not be sent back"):
            pool.call(threading.Lock)
        for unsendable in ((lambda: 1,), (abs, threading.Lock())):
            with pytest.raises(TypeError, match="could not be sent to a worker"):
                pool.call(*unsendable)
        assert pool.call(abs, -5) == 5
        with pytest.raises(BrokenProcessPool):
            pool.call(os._exit, 3)
        with pytest.raises(BrokenProcessPool):
            pool.call(abs, -1)


def test_a_process_is_running_until_it_ends_and_nothing_else_is_a_process() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert process_alive(os.getpid()) and process_alive(child.pid)
    finally:
        child.kill()
        child.wait()
    assert not process_alive(child.pid)
    assert not any(process_alive(pid) for pid in (0, -1, None, "123", True))
