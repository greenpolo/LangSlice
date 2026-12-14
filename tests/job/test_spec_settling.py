"""A job's settings are settled the same way however they are made:
``JobSpec(...)`` and ``JobSpec.model_validate`` give the same job, and making
one warns of nothing."""

from __future__ import annotations

import warnings

from langslice import plugin_api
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
    assert made.plugins == []
    assert isinstance(made.tools_on, plugin_api.ToolsOn)
    assert not made.tools_on.has("zoom")
    assert not validated.tools_on.has("zoom")
    assert made.tools_on.has("look")
