"""Loading ITK for Elastix imports PyTorch and xarray only where the process already has, ITK
converts the arrays of a package only where it did, and threads loading it at once all find
its Elastix classes."""

import subprocess
import sys

SCRIPT = """
import sys
{before}
import numpy as np
from langslice.engines.elastix import load_itk

load_itk().registration.New()
loaded = [name for name in ("torch", "xarray") if name in sys.modules]

import itk
import xarray

given = xarray.DataArray(np.ones((4, 5), np.float32), dims=("y", "x"))
print(",".join(loaded) + "|" + type(itk.image_duplicator(given)).__name__)
"""


def _loaded_and_returned(before: str) -> list[str]:
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT.format(before=before)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.strip().split("|")


def test_itk_loads_for_elastix_without_pytorch_or_xarray() -> None:
    loaded, returned = _loaded_and_returned("")
    assert loaded == ""
    assert returned != "DataArray"


def test_itk_still_converts_the_arrays_of_a_package_imported_before() -> None:
    loaded, returned = _loaded_and_returned("import xarray")
    assert loaded == "xarray"
    assert returned == "DataArray"


THREADS = """
import sys, threading
from langslice.engines.elastix import load_itk

barrier, failures = threading.Barrier(8), []

def work():
    barrier.wait()
    try:
        itk = load_itk()
        itk.parameter_object.New()
        itk.registration.New()
    except Exception as exc:
        failures.append(repr(exc))

pool = [threading.Thread(target=work) for _ in range(8)]
[thread.start() for thread in pool]
[thread.join() for thread in pool]
print("\\n".join(failures))
sys.exit(1 if failures else 0)
"""


def test_threads_loading_itk_at_once_share_one_load() -> None:
    result = subprocess.run(
        [sys.executable, "-c", THREADS], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stdout + result.stderr
