"""``langslice job FOLDER COMMAND``: what a command refuses, and ``python -c``."""

from __future__ import annotations

from pathlib import Path

import pytest

import langslice
from langslice.cli.job.calls import execute
from langslice.cli.job.environment import python
from langslice.core.refusal import RefusalCode
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS


def _job(images: Path) -> str:
    with langslice.create_job(images, positions=POSITIONS, pixel_size_um=PIXEL_SIZE_UM) as job:
        return str(job.folder)


def test_a_tool_is_not_a_command(images: Path) -> None:
    folder = _job(images)
    for name in ("status", "look", "ops"):
        refused = execute(folder, name, [])
        assert refused.error is not None and refused.error["code"] == RefusalCode.BAD_ARGUMENT
        assert "open_job" in refused.error["message"]
        assert "snapshot" in refused.error["message"]


def test_python_takes_no_interpreter_option_but_c(
    images: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = _job(images)
    assert python(folder, ["-m", "json.tool"]) != 0
    assert "-c and a line of code" in capsys.readouterr().out
