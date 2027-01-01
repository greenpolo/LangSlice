"""``langslice job FOLDER COMMAND``: a tool is not a command, and ``python`` takes only ``-c``."""

from __future__ import annotations

import pytest

from langslice.cli.job.calls import execute
from langslice.cli.job.envelope import EXIT_ARGUMENTS, Failed
from langslice.cli.job.environment import python
from tests.slab_job import slab_job


def test_a_tool_is_not_a_command_and_python_takes_no_option_but_c(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with slab_job() as job:
        for name in ("status", "look", "ops"):
            refused = execute(str(job.folder), name, [])
            assert isinstance(refused, Failed) and refused.exit == EXIT_ARGUMENTS
            assert "open_job" in refused.message and "snapshot" in refused.message
        assert python(str(job.folder), ["-m", "json.tool"]) != 0
    assert "-c and a line of code" in capsys.readouterr().out
