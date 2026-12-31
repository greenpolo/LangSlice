"""Importing LangSlice runs OpenBLAS, numpy's and SciPy's BLAS, on one thread, so its thread
pools never run OpenBLAS's threaded routines from several threads at once (a crash on
Windows), unless ``OPENBLAS_NUM_THREADS`` already says how many."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

THREADED_PRODUCTS = """
import os, threading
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
counts = sorted({entry["num_threads"] for entry in threadpool_info()
                 if entry["internal_api"] == "openblas"})
print(os.environ.get("OPENBLAS_NUM_THREADS"), counts)
"""


@pytest.mark.parametrize(("given", "printed"), [(None, "1 [1]"), ("2", "2 [2]")])
def test_openblas_runs_one_thread_unless_the_person_set_a_count(
    given: str | None, printed: str
) -> None:
    environment = {key: value for key, value in os.environ.items() if key != "OPENBLAS_NUM_THREADS"}
    if given is not None:
        environment["OPENBLAS_NUM_THREADS"] = given
    done = subprocess.run(
        [sys.executable, "-c", THREADED_PRODUCTS],
        capture_output=True,
        text=True,
        env=environment,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == printed
