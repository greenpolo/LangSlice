"""A job folder made by a LangSlice older than 0.3.0 is refused, and the refusal says to start
a new job; the current formats open."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import langslice
from langslice.job.folder.layout import JOB_FORMAT_VERSION, JobLayout, read_job_file
from langslice.job.state_file import STATE_FORMAT_VERSION, checkpoint_of
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS


def make_job(images: Path) -> Path:
    """Position the slab job's sections, then close the job."""
    with langslice.create_job(
        images, pixel_size_um=PIXEL_SIZE_UM, preprocess="none", tasks=["position"]
    ) as job:
        assert job.write([job.section(name).placed_at(mm) for name, mm in POSITIONS.items()]).ok
        return Path(job.folder)


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_an_older_state_format_is_refused_with_what_to_do() -> None:
    held = {"plane": "coronal", "slices": []}
    assert checkpoint_of({"format_version": STATE_FORMAT_VERSION, **held}).fields == held
    with pytest.raises(ValueError, match="older than 0.3.0.*Start a new job"):
        checkpoint_of({"format_version": STATE_FORMAT_VERSION - 1, **held})
    with pytest.raises(ValueError, match="newer LangSlice"):
        checkpoint_of({"format_version": STATE_FORMAT_VERSION + 1, **held})


def test_an_older_job_file_is_refused_with_what_to_do(images: Path) -> None:
    folder = make_job(images)
    layout = JobLayout(folder, images)
    current = read_job_file(layout)
    assert current is not None and current["format_version"] == JOB_FORMAT_VERSION
    layout.job_file.write_text(
        json.dumps({**read(layout.job_file), "format_version": JOB_FORMAT_VERSION - 1}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="older than 0.3.0.*Start a new job"):
        read_job_file(layout)
