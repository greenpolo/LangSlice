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
from langslice.runtime import executor
print(executor.map(abs, [-1, -2, -3, -4, -5, -6], processes=True))
print(executor.map(abs, [-7, -8], keep="test"))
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


def test_a_task_error_comes_back_and_a_dead_worker_breaks_the_pool() -> None:
    with WorkerPool(2) as pool:
        assert list(pool.map(abs, [-3, 4])) == [3, 4]
        with pytest.raises(ValueError, match="invalid literal"):
            pool.submit(int, "not a number").result()
        dying = pool.submit(os._exit, 3)
        with pytest.raises(BrokenProcessPool):
            dying.result()
        with pytest.raises(BrokenProcessPool):
            pool.submit(abs, -1)


def test_a_process_is_running_until_it_ends_and_nothing_else_is_a_process() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert process_alive(os.getpid())
        assert process_alive(child.pid)
    finally:
        child.kill()
        child.wait()
    assert not process_alive(child.pid)
    assert not any(process_alive(pid) for pid in (0, -1, None, "123", True))


def test_an_answer_that_cannot_cross_comes_back_as_an_error_saying_so() -> None:
    with WorkerPool(1) as pool:
        with pytest.raises(RuntimeError, match="could not be sent back"):
            pool.submit(threading.Lock).result()


def test_a_task_that_cannot_be_pickled_fails_alone_and_the_worker_lives_on() -> None:
    with WorkerPool(1) as pool:
        with pytest.raises(TypeError, match="could not be sent to a worker"):
            pool.submit(lambda: 1).result()
        with pytest.raises(TypeError, match="could not be sent to a worker"):
            pool.submit(abs, threading.Lock()).result()
        assert pool.submit(abs, -5).result(timeout=60) == 5


def test_tasks_sent_one_after_another_stay_in_one_worker() -> None:
    with WorkerPool(3) as pool:
        assert len({pool.submit(os.getpid).result(timeout=60) for _ in range(6)}) == 1
