"""The laws of a job's settings that past fixes restored, for every job.

A job is its tasks and the facts it is given. Each test draws those freely
and names the fix whose bug it would have caught, or the decision it holds.
"""

from __future__ import annotations

import warnings
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from langslice.job.settings.spec import JobSpec

TASKS = ("position", "transform", "nonlinear")
DOORS = ("mcp", "cli")
MANY = settings(max_examples=60, deadline=None)

task_lists = st.lists(st.sampled_from(TASKS), min_size=1, max_size=3, unique=True)
fact_lists = st.lists(st.text(min_size=1, max_size=20).filter(str.strip), max_size=3)


def made(tasks: list[str], facts: list[str]) -> JobSpec:
    """The job of these settings."""
    return JobSpec(image_folder=".", atlas="allen_mouse_25um", tasks=tasks, facts=facts)


@MANY
@given(task_lists, fact_lists)
def test_a_job_is_settled_alike_however_it_is_made(tasks: list[str], facts: list[str]) -> None:
    """8aea83fd: the constructor, validation and a saved job read back all
    give one job, and settling it again changes nothing."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = made(tasks, facts)
        given_settings: dict[str, Any] = {
            "image_folder": ".",
            "atlas": "allen_mouse_25um",
            "tasks": tasks,
            "facts": facts,
        }
        assert JobSpec.model_validate(given_settings) == spec
        assert JobSpec.model_validate({**given_settings, "tasks": tasks[::-1]}).active_tasks == (
            spec.active_tasks
        )
        saved = spec.model_dump()
        assert JobSpec.model_validate(saved) == spec
        assert JobSpec.model_validate(saved).model_dump() == saved
