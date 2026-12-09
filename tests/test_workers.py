"""LangSlice's worker processes run the tasks they are sent and never the caller's script."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pytest

from langslice.doors.library.handle import opened_behind
from langslice.runtime.files import Records
from langslice.runtime.pool import WorkerPool
from langslice.runtime.processes import process_alive

UNGUARDED = """
print("script ran")
from langslice.runtime.pool import map_processes, process_pool
with process_pool(6) as pool:
    print(pool is not None, map_processes(abs, [-1, -2, -3, -4, -5, -6], pool))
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
    assert "True [1, 2, 3, 4, 5, 6]" in done.stdout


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


def test_a_record_is_read_back_whole_and_a_damaged_one_is_none(tmp_path: Path) -> None:
    records = Records(tmp_path / "runs")
    assert records.all() == [] and records.read("missing") is None
    records.write("r1", {"id": "r1", "pid": os.getpid(), "state": "running"})
    (tmp_path / "runs" / "r2.json").write_text("{not json", encoding="utf-8")
    assert records.read("r1") == {"id": "r1", "pid": os.getpid(), "state": "running"}
    assert sorted(records.names()) == ["r1", "r2"]
    assert records.all() == [records.read("r1")]


def test_background_work_of_another_live_process_is_seen_and_holds_its_sections() -> None:
    import json
    import time

    from tests.synthetic_job import synthetic_job

    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        with synthetic_job() as handle:
            job = opened_behind(handle).job
            records = job.layout.work_dir
            records.mkdir(parents=True, exist_ok=True)
            for pid, name in ((sleeper.pid, "w1"), (2**22 + 7, "w2")):
                (records / f"{pid}-{name}.json").write_text(
                    json.dumps(
                        {
                            "id": name,
                            "pid": pid,
                            "kind": "stalign_lddmm",
                            "sections": ["s1.png"],
                            "status": "running",
                            "started": time.time(),
                            "finished": None,
                        }
                    ),
                    encoding="utf-8",
                )
            seen = job.background.elsewhere()
            assert [(work.id, work.pid) for work in seen] == [("w1", sleeper.pid)]
            refusal = job.busy_refusal(["s1.png"])
            assert refusal is not None
            assert f"in process {sleeper.pid}" in str(refusal.payload())
            assert job.busy_refusal(["s0.png"]) is None
            listed = handle.status()["background_running_elsewhere"]
            assert listed[0]["process"] == sleeper.pid
    finally:
        sleeper.kill()
        sleeper.wait()
