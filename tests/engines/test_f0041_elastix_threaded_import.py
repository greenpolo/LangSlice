"""F0041: Elastix fits started from several threads must all find ``itk.ParameterObject``."""

import subprocess
import sys

SCRIPT = """
import sys, threading
from langslice.engines.elastix import load_itk

threads = 8
barrier = threading.Barrier(threads)
failures = []

def work():
    barrier.wait()
    try:
        itk = load_itk()
        itk.ParameterObject.New()
        itk.ElastixRegistrationMethod
    except Exception as exc:
        failures.append(repr(exc))

pool = [threading.Thread(target=work) for _ in range(threads)]
for thread in pool:
    thread.start()
for thread in pool:
    thread.join()
print("\\n".join(failures))
sys.exit(1 if failures else 0)
"""


def test_f0041_threads_share_one_itk_load() -> None:
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stdout + result.stderr
