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


def test_an_old_job_file_opens_without_the_settings_that_are_gone() -> None:
    old = {
        "image_folder": ".",
        "model": "gpt",
        "preprocess": "auto",
        "image_resolution": "medium",
        "position": {"thickness_um": 40, "playbook": True, "notes": "start at the bulb"},
        "transform": {"notes": "left is notched"},
        "nonlinear": {"notes": ""},
    }
    opened = JobSpec.from_dict(old)
    assert opened.position.thickness_um == 40
    assert "nonlinear" not in opened.to_dict() and "notes" not in opened.to_dict()["position"]
    assert "image_resolution" not in opened.to_dict()
