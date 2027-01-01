"""Elastix: a failed run says Elastix's own reason with the parameter that decides it, an affine
turned or scaled far says so, ITK loads without PyTorch or xarray (and once across threads), and
a script's own initial transform stays out of the task a worker is sent."""

from __future__ import annotations

import pickle
import subprocess
import sys
from typing import Any, NoReturn

import numpy as np
import pytest

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform
from langslice.engines import ElastixAffineRegistration
from langslice.engines import elastix as elastix_engine
from langslice.engines.elastix import moved_warning, stopped_message
from langslice.runtime.processes import child_environment
from tests.registration_calls import elastix
from tests.slab_job import POSITIONS, fit_affine, slab_job

ITK_SAID = (
    "D:\\a\\im\\build\\elx-src\\Core\\Main\\itkElastixRegistrationMethod.hxx:389:\n"
    "ITK ERROR: ElastixRegistrationMethod(0000021033B719E0): Internal elastix error: "
    "See elastix log (use LogToConsoleOn() or LogToFileOn())."
)
OUTSIDE_LOG = (
    "(RequiredRatioOfValidSamples 0.25)\n"
    "103\t-0.330783\t-0.204409\n"
    "Stopping condition: Error in metric.\n"
    'Location: "ElastixTemplate - Run()"\n'
    "Description: ITK ERROR: AdvancedMattesMutualInformationMetric(0000022039D1D0A0): "
    "Too many samples map outside moving image buffer: 1003 / 4096\n"
    "Error occurred during actual registration.\n"
)
LOADING = """
import sys, threading
{before}
import numpy as np
from langslice.engines.elastix import load_itk

barrier, failures = threading.Barrier(8), []

def work():
    barrier.wait()
    try:
        load_itk().parameter_object.New()
        load_itk().registration.New()
    except Exception as exc:
        failures.append(repr(exc))

pool = [threading.Thread(target=work) for _ in range(8)]
[thread.start() for thread in pool]
[thread.join() for thread in pool]
assert not failures, failures
loaded = [name for name in ("torch", "xarray") if name in sys.modules]
import itk, xarray
given = xarray.DataArray(np.ones((4, 5), np.float32), dims=("y", "x"))
print(",".join(loaded) + "|" + type(itk.image_duplicator(given)).__name__)
"""


def test_a_failed_run_is_told_in_elastixs_words_with_its_parameter() -> None:
    said = stopped_message(OUTSIDE_LOG, ITK_SAID)
    assert said.splitlines() == [said] and len(said) < 230
    assert "1003 of 4096" in said and "RequiredRatioOfValidSamples (0.25)" in said
    assert "parameters=" in said and "initial_transform=" in said
    assert "0000022039D1D0A0" not in said and "Internal elastix error" not in said
    log = OUTSIDE_LOG.replace("Samples 0.25)", "Samples 0.1)")
    assert "RequiredRatioOfValidSamples (0.1)" in stopped_message(log, ITK_SAID)
    other = (
        "Description: ITK ERROR: ImageRandomCoordinateSampler(000001): Could not find enough "
        "image samples within reasonable time. Probably the mask is too small\n"
    )
    assert stopped_message(other, ITK_SAID) == (
        "Elastix stopped: Could not find enough image samples within reasonable time. "
        "Probably the mask is too small"
    )
    assert stopped_message("", ITK_SAID) == ITK_SAID


@pytest.mark.parametrize(
    ("degrees", "scale", "said"),
    [
        (-86.0, 1.0, "rotated -86 degrees"),
        (45.0, 1.0, "rotated 45 degrees"),
        (0.0, 1.55, "scaled 1.55x"),
        (0.0, 0.6, "scaled 0.60x"),
        (29.0, 1.0, ""),
        (-10.0, 1.45, ""),
        (5.0, 0.7, ""),
    ],
)
def test_an_affine_moved_far_from_its_start_says_by_how_much(
    degrees: float, scale: float, said: str
) -> None:
    angle = np.radians(degrees)
    turn = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    warned = moved_warning(turn)
    assert (said in warned and "overlay" in warned) if said else warned == ""


@pytest.mark.parametrize(("before", "loaded"), [("", ""), ("import xarray", "xarray")])
def test_itk_loads_once_across_threads_converting_only_the_packages_already_imported(
    before: str, loaded: str
) -> None:
    script = LOADING.format(before=before)
    run = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
        env=child_environment(),
        check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    found, kind = run.stdout.strip().split("|")
    assert found == loaded and (kind == "DataArray") == bool(loaded)


class ScriptShift(AffineTransform):
    """A transform class another process cannot rebuild, as one in a script's ``__main__``."""

    def __reduce__(self) -> NoReturn:
        raise pickle.PicklingError("ScriptShift lives in the script's __main__")


def test_a_transform_of_the_scripts_own_stays_out_of_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def sent(function: Any, *args: Any, **_kwargs: Any) -> Any:
        pickle.dumps((function, args))
        return np.eye(3), "test"

    monkeypatch.setattr(elastix_engine, "elastix_in_workers", lambda: True)
    monkeypatch.setattr(elastix_engine.executor, "run", sent)
    values = np.random.default_rng(0).uniform(0.0, 1.0, (24, 32)).astype(np.float32)
    image = Image.from_spacing(values, (0.05, 0.05))
    initial = ScriptShift(np.array([[1.0, 0.0, 0.1], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    with pytest.raises(pickle.PicklingError):
        pickle.dumps(initial)
    result = ElastixAffineRegistration().register(image, image, initial_transform=initial)
    assert np.allclose(result.transform.transform_points(np.array([[0.2, 0.3]])), [[0.3, 0.3]])


@pytest.mark.slow
def test_masks_that_do_not_meet_refuse_the_fit_with_elastixs_reason() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, ["s0.png"])
        section = job.section("s0.png")
        width, height = section.fixed_size
        left = np.zeros((height, width), bool)
        left[:, : width // 4] = True
        right = np.zeros(np.asarray(section.plane.sample("annotation")).shape, bool)
        right[:, 3 * right.shape[1] // 4 :] = True
        fitted = elastix(section, fixed_mask=left, moving_mask=right, edges=False)
        assert not fitted and len(fitted.failed) == 1
        reason = str(fitted.failed[0].refusal)
        assert "Elastix stopped" in reason and "RequiredRatioOfValidSamples" in reason
        assert "Internal elastix error" not in reason
        assert not elastix(section, edges=False).failed
