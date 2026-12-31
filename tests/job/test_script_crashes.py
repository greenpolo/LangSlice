"""A script that crashes in native code names its line, one stopped by a refusal ends with a
line that says ``Error``, and a tool takes a ``Section`` where it takes a filename."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import langslice
from langslice.core.refusal import RefusedError
from tests.slab_job import POSITIONS, slab_job


def test_what_the_engines_return_is_imported_from_the_engines() -> None:
    from langslice.engines import Registration, Registrations

    assert Registrations is langslice.Registrations
    assert Registration is langslice.Registration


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
