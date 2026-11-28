"""SPOmiAlign and DeepSlice exist only where their packages import: without
LangSlice's ``engines`` extra no door builds them and no text a model reads
names them, and a task they would have served is refused like any task
whose writers are all off."""

from __future__ import annotations

import pytest

from langslice import plugin_api
from langslice.job.settings import tool_table
from langslice.job.settings.spec import JobSpec
from langslice.tools import catalog
from langslice.tools.descriptions.description import DescriptionFacts
from langslice.tools.descriptions.render import declaration

ENGINE_TOOLS = ("spomialign", "deepslice_place")


def a_job(**settings: object) -> JobSpec:
    return JobSpec(
        image_folder=".",
        tasks=["position", "transform", "nonlinear"],
        atlas="allen_mouse_25um",
        enabled=["deepslice_place"],
        **settings,
    )


def every_text(spec: JobSpec) -> str:
    facts = DescriptionFacts.from_spec(spec, auto=True)
    return "\n".join(declaration(name, facts).text for name in catalog.enabled(spec))


@pytest.mark.parametrize("installed", [True, False])
def test_the_engine_tools_follow_their_packages(
    monkeypatch: pytest.MonkeyPatch, installed: bool
) -> None:
    monkeypatch.setattr(tool_table, "importable", lambda _module: installed)
    spec = a_job()
    built = catalog.enabled(spec)
    assert isinstance(spec.tools_on, plugin_api.ToolsOn)
    text = every_text(spec)
    for name in ENGINE_TOOLS:
        assert (name in built) is installed
        assert spec.tools_on.has(name) is installed
        if not installed:
            assert name not in text


def test_a_task_left_to_a_missing_engine_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool_table, "importable", lambda _module: False)
    with pytest.raises(ValueError, match="transform task is on"):
        a_job(disabled=["interactive_transform", "elastix_affine"])
