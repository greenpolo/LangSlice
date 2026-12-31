"""Several processes appending to one job's events.jsonl lose and garble no line."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

WRITER = """
import sys
from pathlib import Path
from langslice.job.folder.events import CliCall
from langslice.job.folder.layout import JobLayout
layout = JobLayout(Path(sys.argv[1]))
for index in range(int(sys.argv[3])):
    layout.log(CliCall(tool=sys.argv[2], args=(str(index), "x" * 6000)))
"""


def test_concurrent_processes_append_whole_lines(tmp_path: Path) -> None:
    writers, lines = 6, 150
    processes = [
        subprocess.Popen([sys.executable, "-c", WRITER, str(tmp_path), str(name), str(lines)])
        for name in range(writers)
    ]
    assert [process.wait(timeout=300) for process in processes] == [0] * writers
    found = (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in found]
    assert len(records) == writers * lines
    assert {(r["tool"], r["args"][0]) for r in records} == {
        (str(w), str(i)) for w in range(writers) for i in range(lines)
    }
