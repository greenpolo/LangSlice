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
[thread.start() for thread in threads]
[thread.join() for thread in threads]
counts = sorted({entry["num_threads"] for entry in threadpool_info()
                 if entry["internal_api"] == "openblas"})
print(os.environ.get("OPENBLAS_NUM_THREADS"), counts)
"""


KEPT_COUNT = """
import os
import numpy as np
import langslice
from threadpoolctl import threadpool_info
counts = sorted({entry["num_threads"] for entry in threadpool_info()
                 if entry["internal_api"] == "openblas"})
print(os.environ.get("OPENBLAS_NUM_THREADS"), counts)
"""


@pytest.mark.parametrize(
    ("script", "given", "printed"),
    [(THREADED_PRODUCTS, None, "1 [1]"), (KEPT_COUNT, "2", "2 [2]")],
)
def test_openblas_runs_one_thread_unless_the_person_set_a_count(
    script: str, given: str | None, printed: str
) -> None:
    """The threaded products run only on the one thread LangSlice sets: with a count the
    person set, several threads at once are the crash this guards against."""
    environment = {key: value for key, value in os.environ.items() if key != "OPENBLAS_NUM_THREADS"}
    environment |= {} if given is None else {"OPENBLAS_NUM_THREADS": given}
    run = [sys.executable, "-c", script]
    done = subprocess.run(run, capture_output=True, text=True, env=environment, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == printed
