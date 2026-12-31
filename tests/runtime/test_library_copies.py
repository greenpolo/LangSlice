"""A process running a library copy that matches the release sends its fits to the one engine
service; a process running an edited copy runs them itself."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import psutil
import pytest

from langslice.job.library_copy import make_copy
from langslice.runtime import executor
from langslice.runtime.processes import LIBRARY_VARIABLE, build, child_environment


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The service switched on, its files in a folder of this test; it is stopped after."""
    folder = tmp_path / "service"
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "on")
    monkeypatch.setenv(executor.FOLDER_VARIABLE, str(folder))
    monkeypatch.setattr(executor, "_FAILED_AT", [])
    yield folder
    for address in folder.glob("address-*.json"):
        with contextlib.suppress(psutil.NoSuchProcess):
            psutil.Process(int(json.loads(address.read_text(encoding="utf-8"))["pid"])).kill()


def test_a_copy_like_the_release_uses_the_service_and_an_edited_one_runs_here(
    service: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = make_copy(tmp_path / "agent")
    monkeypatch.setenv(LIBRARY_VARIABLE, str(copy.parent))
    served = executor.run(os.getpid)
    (address,) = service.glob("address-*.json")
    assert served == json.loads(address.read_text(encoding="utf-8"))["pid"] != os.getpid()
    edited = copy / "engines" / "fireants.py"
    edited.write_text(f"{edited.read_text(encoding='utf-8')}\nEDITED = True\n", encoding="utf-8")
    assert executor.run(os.getpid) == os.getpid()
    assert executor.service_gpu() is None


def test_a_process_running_a_copy_finds_the_releases_service(tmp_path: Path) -> None:
    copy = make_copy(tmp_path / "agent")
    found = subprocess.run(
        [sys.executable, "-c", "from langslice.runtime.processes import build; print(build())"],
        capture_output=True,
        text=True,
        env=child_environment({LIBRARY_VARIABLE: str(copy.parent)}),
        check=True,
    )
    assert found.stdout.strip() == build()
