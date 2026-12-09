"""The detached process of ``langslice job FOLDER python --background SCRIPT``.

``python -m langslice.doors.commands.job.script_run FOLDER RUN_ID PYTHON
SCRIPT [ARGS ...]`` marks the run as running (its pid), runs the script with
the job's python, its output going to the run's log (this process's stdout),
and records its exit code as the run's answer (``result.exit``), which
``wait`` returns; ``wait`` itself exits 0, its own codes meaning what they
mean for every command.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from langslice.doors.commands.job import background
from langslice.doors.commands.job.envelope import Envelope
from langslice.job.folder.layout import JobLayout


def main(argv: list[str]) -> int:
    """Run the script and record how it ended."""
    folder, run_id, interpreter, *script = argv
    layout = JobLayout(Path(folder))
    background.begin(layout, run_id)
    sys.stdout.flush()
    try:
        code = subprocess.call([interpreter, *script], stdin=subprocess.DEVNULL)
    except KeyboardInterrupt:
        code = 130
    answer = Envelope(result={"exit": code, "script": script})
    background.finish(layout, run_id, answer.to_dict(), 0)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
