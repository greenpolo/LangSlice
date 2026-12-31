"""What four agents registering the Kondo rat brains stumbled on stays fixed.

``from langslice.engines import Registrations`` failed in every run, under a
``LIBRARY.md`` heading that called the class what the engines return; a
tool's method refused the ``Section`` the engines had just been given; a
stack search on the processor ended with exit 139 (an access violation) and
an empty log; a script stopped by a refusal printed nothing a loop watching
its log for ``Error`` could find.
"""

from __future__ import annotations

import faulthandler
import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

import langslice
from langslice.core.refusal import RefusedError
from langslice.verbs import handle as handle_job
from langslice.verbs.library_reference import library_text
from tests.slab_job import POSITIONS, slab_job


def test_what_the_engines_return_is_imported_from_the_engines() -> None:
    from langslice.engines import Registration, Registrations

    assert Registrations is langslice.Registrations
    assert Registration is langslice.Registration
    assert {"Registration", "Registrations"} <= set(langslice.engines.__all__)


def test_every_import_path_library_md_gives_a_class_heading_imports(tmp_path: Path) -> None:
    text = library_text(str(tmp_path))
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    paths = [
        path
        for heading in headings
        for path in re.findall(r"langslice(?:\.\w+)+", heading)
        if path.rsplit(".", 1)[-1][0].isupper()
    ]
    assert "langslice.Registrations" in paths and "langslice.Registration" in paths
    for path in paths:
        module, name = path.rsplit(".", 1)
        assert hasattr(importlib.import_module(module), name), path
    engines = text.split("## langslice.engines\n", 1)[1].split("\n## ", 1)[0]
    assert "- `register(...)`" in engines


def test_opening_a_job_has_a_native_crash_say_where_the_script_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(faulthandler, "is_enabled", lambda: False)
    monkeypatch.setattr(faulthandler, "enable", lambda: calls.append("enable"))
    handle_job.tell_crashes.cache_clear()
    with slab_job(positions=POSITIONS):
        assert calls == ["enable"]
    with slab_job(positions=POSITIONS):
        assert calls == ["enable"]

    def no_standard_error() -> None:
        raise RuntimeError("sys.stderr is None")

    monkeypatch.setattr(faulthandler, "enable", no_standard_error)
    handle_job.tell_crashes.cache_clear()
    handle_job.tell_crashes()
    handle_job.tell_crashes.cache_clear()


def test_a_native_crash_in_a_script_names_the_line_it_was_on(tmp_path: Path) -> None:
    script = tmp_path / "crash.py"
    script.write_text(
        "import faulthandler\n"
        "from langslice.verbs import handle\n"
        "handle.tell_crashes()\n"
        "def fit():\n"
        "    faulthandler._sigsegv()\n"
        "fit()\n",
        encoding="utf-8",
    )
    ended = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=120, check=False
    )
    assert ended.returncode != 0
    assert "Fatal Python error" in ended.stderr or "fatal exception" in ended.stderr
    assert 'crash.py", line 5 in fit' in ended.stderr


def test_a_script_stopped_by_a_refusal_ends_with_a_line_that_says_error(tmp_path: Path) -> None:
    script = tmp_path / "refused.py"
    script.write_text(
        "from langslice import engines\nengines.register(['s001.png'], None)\n", encoding="utf-8"
    )
    ended = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=300, check=False
    )
    last = ended.stderr.strip().splitlines()[-1]
    assert ended.returncode == 1
    assert last.startswith("langslice.core.refusal.RefusedError: method is an object with register")
    assert RefusedError.__name__.endswith("Error")


def test_a_tools_method_takes_a_section_where_it_takes_a_filename() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section("s1.png")
        marked = job.mark_damage(section, ["root"], note="lost")
        assert marked["status"] == "ok", marked
        assert job.section("s1.png").damaged_regions == ("root",)
        assert job.section("s0.png").damaged_regions == ()
        drawn = job.look(mode="section", sections=[job.section("s0.png"), section])
        assert drawn["status"] == "ok", drawn
        assert len(drawn.pictures) == 2
