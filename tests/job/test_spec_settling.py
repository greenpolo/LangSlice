"""A job's settings are settled the same way however they are made:
``JobSpec(...)`` and ``JobSpec.model_validate`` give the same job, and making
one warns of nothing."""

from __future__ import annotations

import warnings

from langslice.job.settings.spec import JobSpec


def test_a_spec_is_settled_alike_by_init_and_validate() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        made = JobSpec(image_folder=".", atlas="allen_mouse_25um", facts=["Stained for NeuN."])
        validated = JobSpec.model_validate(
            {"image_folder": ".", "atlas": "allen_mouse_25um", "facts": ["Stained for NeuN."]}
        )
    assert made == validated
    assert made.facts == ["Stained for NeuN."]


def test_a_registration_file_is_not_combined_with_what_it_supplies() -> None:
    import pytest

    with pytest.raises(ValueError, match="cannot be combined with transform.angles"):
        JobSpec.make(".", registration=True, transform={"angles": True})
    with pytest.raises(ValueError, match="cannot be combined with"):
        JobSpec.make(".", registration=True, inputs={"positions": {"a.png": 1.0}})
    assert JobSpec.make(".", registration=True).tasks == ["nonlinear"]
