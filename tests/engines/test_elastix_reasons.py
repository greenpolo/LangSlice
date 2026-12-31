"""A failed Elastix run says Elastix's own reason (not ITK's "See elastix log"), with the
parameter that decides it, and an affine that came back turned or scaled far says so."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.engines.elastix import moved_warning, stopped_message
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
    "itk::ExceptionObject (0000006852935920)\n"
    'Location: "ElastixTemplate - Run()"\n'
    "File: D:\\a\\elx-src\\Common\\CostFunctions\\itkAdvancedImageToImageMetric.hxx\n"
    "Line: 766\n"
    "Description: ITK ERROR: AdvancedMattesMutualInformationMetric(0000022039D1D0A0): "
    "Too many samples map outside moving image buffer: 1003 / 4096\n"
    "Error occurred during actual registration.\n"
)


def test_too_few_points_inside_the_atlas_mask_is_said_with_its_parameter() -> None:
    said = stopped_message(OUTSIDE_LOG, ITK_SAID)
    assert said.splitlines() == [said]
    assert "1003 of 4096" in said
    assert "RequiredRatioOfValidSamples (0.25)" in said
    assert "parameters=" in said and "initial_transform=" in said
    assert "0000022039D1D0A0" not in said and "Internal elastix error" not in said
    assert len(said) < 230
    log = OUTSIDE_LOG.replace(
        "(RequiredRatioOfValidSamples 0.25)", "(RequiredRatioOfValidSamples 0.1)"
    )
    assert "RequiredRatioOfValidSamples (0.1)" in stopped_message(log, ITK_SAID)


def test_any_other_stop_is_told_in_elastixs_words_and_no_log_in_itks() -> None:
    log = (
        "Description: ITK ERROR: ImageRandomCoordinateSampler(000001): Could not find enough "
        "image samples within reasonable time. Probably the mask is too small\n"
    )
    assert stopped_message(log, ITK_SAID) == (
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


@pytest.mark.slow
def test_masks_that_do_not_meet_refuse_the_fit_with_elastixs_reason() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, ["s0.png"])
        section = job.section("s0.png")
        width, height = section.fixed_size
        left = np.zeros((height, width), bool)
        left[:, : width // 4] = True
        native = np.asarray(section.plane.sample("annotation"))
        right = np.zeros(native.shape, bool)
        right[:, 3 * native.shape[1] // 4 :] = True
        fitted = elastix(
            section,
            fixed_mask=left,
            moving_mask=right,
            edges=False,
        )
        assert not fitted and len(fitted.failed) == 1
        reason = str(fitted.failed[0].refusal)
        assert "Elastix stopped" in reason and "RequiredRatioOfValidSamples" in reason
        assert "Internal elastix error" not in reason
        whole = elastix(section, edges=False)
        assert len(whole) == 1 and not whole.failed
