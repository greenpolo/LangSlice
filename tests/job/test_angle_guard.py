"""Cutting angles move every section, so a call naming only some sections cannot set them."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack
from langslice.job.settings.tools_on import ToolsOn
from langslice.tools.changing.positions import position_sections

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job


def _job(ids: list[str]) -> Job:
    stack = Stack.model_construct(slices=[Section.model_construct(id=i) for i in ids])
    return cast("Job", SimpleNamespace(state=stack, spec=SimpleNamespace(tools_on=ToolsOn())))


def test_angles_with_the_positions_of_some_sections_are_refused() -> None:
    job = _job(["a__s01.png", "a__s02.png", "a__s03.png"])
    with pytest.raises(RefusedError) as refused:
        position_sections(
            job,
            cast("Workspace", None),
            [{"id": "a__s01.png", "position_mm": 5.0}],
            {"pitch_deg": -4.0, "yaw_deg": 0.0},
        )
    assert refused.value.code == RefusalCode.BAD_ARGUMENT
    assert "all 3 sections" in str(refused.value)
    assert "writes nothing" in str(refused.value)
