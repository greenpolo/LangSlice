"""A job's own environment imports the LangSlice that made it."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import langslice
from langslice.cli.job import environment


def test_f0042_a_jobs_scripts_import_the_langslice_that_runs(tmp_path: Path) -> None:
    layout: Any = SimpleNamespace(folder=tmp_path)
    environment._make(layout)
    (found,) = environment.env_dir(layout).rglob(environment.PARENT_PTH)
    pth = found.read_text(encoding="utf-8")
    own = Path(langslice.__file__).resolve().parents[1]
    assert repr(str(own)) in pth.splitlines()[0]
