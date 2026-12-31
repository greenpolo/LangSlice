"""A job's settings are settled alike however they are made, warn of nothing, check what they
are given once and open from an old job file."""

from __future__ import annotations

import warnings

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from langslice.job.settings.spec import JobSpec


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.sampled_from(["position", "transform", "nonlinear"]), min_size=1, unique=True),
    st.lists(st.text(min_size=1, max_size=20).filter(str.strip), max_size=3),
)
def test_a_job_is_settled_alike_however_it_is_made(tasks: list[str], facts: list[str]) -> None:
    given_settings = {"image_folder": ".", "atlas": "allen_mouse_25um", "tasks": tasks}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = JobSpec(image_folder=".", atlas="allen_mouse_25um", tasks=tasks, facts=facts)
        assert JobSpec.model_validate({**given_settings, "facts": facts}) == spec
        saved = spec.model_dump()
        assert JobSpec.model_validate(saved) == spec
        assert JobSpec.model_validate(saved).model_dump() == saved


def test_a_registration_file_is_not_combined_with_what_it_supplies() -> None:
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
        "transform": {"notes": "left is notched", "hemisphere_cue": "a notch", "angles": True},
        "nonlinear": {"notes": ""},
        "force_view": True,
    }
    opened = JobSpec.from_dict(old)
    assert opened.position.thickness_um == 40
    saved = opened.to_dict()
    assert not {"nonlinear", "transform", "force_view", "image_resolution"} & set(saved)
    assert "notes" not in saved["position"]


def test_supplied_inputs_are_checked_once_and_saved_as_given() -> None:
    spec = JobSpec.make(
        ".",
        inputs={
            "positions": {"a.png": 1},
            "transforms": {"a.png": [1, 0, 0, 0, -1, 0]},
            "angles": {"a.png": {"pitch": 2}},
            "orientation": {"a.png": {"rotation_deg": 450}},
            "damaged_regions": {"a.png": [672, "CTX:left"]},
        },
    )
    assert spec.inputs.section_angles()["a.png"].pitch == 2.0
    assert spec.inputs.stack_angles() is None
    saved = spec.to_dict()["inputs"]
    assert saved["transforms"]["a.png"] == {
        "kind": "interactive",
        "params": [1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
    }
    transforms = spec.inputs.transforms
    assert transforms is not None and transforms["a.png"].mirrored
    older = {"a.png": {**saved["transforms"]["a.png"], "mirrored": True}}
    assert JobSpec.make(".", inputs={"transforms": older}).inputs.transforms == transforms
    assert saved["orientation"] == {"a.png": {"rotation_deg": 90}}
    assert saved["damaged_regions"] == {"a.png": ["672", "CTX:left"]}
    assert JobSpec.from_dict(spec.to_dict()) == spec
    assert JobSpec.make(".", inputs={"angles": {}}).inputs.angles is None
    for wrong in (
        {"angles": {"pitch": 1, "a.png": {"pitch": 2}}},
        {"angles": {"pitch": True}},
        {"pixel_size_um": -1.0},
        {"transforms": {"a.png": [1, 2]}},
        {"orientation": {"a.png": {"rotation_deg": 45}}},
        {"damaged_regions": {"a.png": ["CTX:up"]}},
        {"bogus": 1},
    ):
        with pytest.raises(ValueError, match="inputs"):
            JobSpec.make(".", inputs=wrong)
    with pytest.raises(ValueError, match="sagittal"):
        JobSpec.make(".", plane="sagittal", inputs={"damaged_regions": {"a.png": ["CTX:left"]}})
