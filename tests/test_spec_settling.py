"""A job's settings are settled the same way however they are made:
``JobSpec(...)`` and ``JobSpec.model_validate`` give the same ``enabled`` and
``plugins``, and making one warns of nothing."""

from __future__ import annotations

import warnings

from langslice import plugin_api
from langslice.job.settings.spec import JobSpec, NonlinearSpec

DEEPSLICE = "langslice.engines.deepslice.plugin:tools"


def test_a_spec_is_settled_alike_by_init_and_validate() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        made = JobSpec(
            image_folder=".",
            atlas="allen_mouse_25um",
            nonlinear=NonlinearSpec(provider="openai-api"),
            plugins=[DEEPSLICE],
        )
        validated = JobSpec.model_validate(
            {
                "image_folder": ".",
                "atlas": "allen_mouse_25um",
                "nonlinear": {"provider": "openai-api"},
                "plugins": [DEEPSLICE],
            }
        )
    assert made == validated
    assert made.enabled == ["deepslice_place", "trace_borders"]
    assert made.plugins == []
    assert isinstance(made.tools_on, plugin_api.ToolsOn)
