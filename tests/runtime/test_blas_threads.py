"""Importing LangSlice runs OpenBLAS, numpy's and SciPy's BLAS, on one thread, so its thread
pools never run OpenBLAS's threaded routines from several threads at once (a crash on
Windows), unless ``OPENBLAS_NUM_THREADS`` already says how many."""

from __future__ import annotations

import os
import subprocess
import sys

THREADED_PRODUCTS = """
import threading
import numpy as np
points = np.random.default_rng(0).random((1_800_000, 2))
affine = np.eye(3)
points @ affine[:2, :2].T
import langslice
from threadpoolctl import threadpool_info

def products():
    for _ in range(100):
        float((points @ affine[:2, :2].T + affine[:2, 2]).sum())

threads = [threading.Thread(target=products) for _ in range(4)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
import os
counts = sorted({entry["num_threads"] for entry in threadpool_info()
                 if entry["internal_api"] == "openblas"})
print(os.environ.get("OPENBLAS_NUM_THREADS"), counts)
"""


KEPT_COUNT = """
import numpy as np
import langslice
from threadpoolctl import threadpool_info
import os
counts = sorted({entry["num_threads"] for entry in threadpool_info()
                 if entry["internal_api"] == "openblas"})
print(os.environ.get("OPENBLAS_NUM_THREADS"), counts)
"""


def _run(script: str, variable: str | None) -> subprocess.CompletedProcess[str]:
    environment = {key: value for key, value in os.environ.items() if key != "OPENBLAS_NUM_THREADS"}
    if variable is not None:
        environment["OPENBLAS_NUM_THREADS"] = variable
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=environment,
        timeout=600,
        check=False,
    )


def test_openblas_loaded_before_langslice_runs_one_thread_and_threads_share_it() -> None:
    done = _run(THREADED_PRODUCTS, None)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split()[0] == "1"
    assert done.stdout.strip().endswith("[1]")


def test_a_count_the_person_set_is_kept() -> None:
    done = _run(KEPT_COUNT, "2")
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "2 [2]"
