"""The engine service runs a task from an agent's own library copy in a worker process of that
copy: the copy's code runs, identical copies share a worker, an edit gets a fresh worker and a
copy that does not import fails with the file named."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import psutil
import pytest

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.spomialign_fit.api import _check_matching as check_matching
from langslice.runtime import executor
from langslice.runtime.processes import LIBRARY_VARIABLE, build, child_environment

COPY_SOURCE = (
    "import os\n\n\ndef _check_matching(initial_transform, max_match_shift_um, matches):\n"
    "    return ({word!r}, os.getpid())\n"
)


def _copy(root: Path, word: str) -> Path:
    """A library copy whose SPOmiAlign check answers *word* and its process id."""
    module = root / "langslice" / "engines" / "spomialign_fit"
    module.mkdir(parents=True, exist_ok=True)
    (root / "langslice" / "engines" / "__init__.py").write_text("", encoding="utf-8")
    (module / "__init__.py").write_text("", encoding="utf-8")
    (module / "api.py").write_text(COPY_SOURCE.format(word=word), encoding="utf-8")
    return root


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The service switched on, its files in a folder of this test; it and its workers stopped
    after."""
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "on")
    monkeypatch.setenv(executor.FOLDER_VARIABLE, str(tmp_path / "service"))
    monkeypatch.delenv(LIBRARY_VARIABLE, raising=False)
    monkeypatch.setattr(executor, "_FAILED_AT", [])
    yield tmp_path / "service"
    for address in (tmp_path / "service").glob("address-*.json"):
        pid = int(json.loads(address.read_text(encoding="utf-8"))["pid"])
        with contextlib.suppress(psutil.NoSuchProcess):
            started = psutil.Process(pid)
            for child in started.children(recursive=True):
                with contextlib.suppress(psutil.NoSuchProcess):
                    child.kill()
            started.kill()


def _service_pid(folder: Path) -> int:
    (address,) = folder.glob("address-*.json")
    return int(json.loads(address.read_text(encoding="utf-8"))["pid"])


def _gone(pid: int, wait_s: float = 20.0) -> bool:
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if not psutil.pid_exists(pid):
            return True
        with contextlib.suppress(psutil.NoSuchProcess):
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        time.sleep(0.1)
    return False


def test_a_copys_task_runs_the_copys_code_and_a_release_task_the_releases(
    service: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = _copy(tmp_path / "copy", "copy one")
    monkeypatch.setenv(LIBRARY_VARIABLE, str(copy))
    word, worker = executor.run(check_matching, "none", None, 1)
    assert word == "copy one"
    assert worker not in (os.getpid(), _service_pid(service))
    monkeypatch.delenv(LIBRARY_VARIABLE)
    with pytest.raises(RefusedError) as raised:
        executor.run(check_matching, "none", None, 1)
    assert raised.value.code == RefusalCode.BAD_ARGUMENT
    assert executor.run(os.getpid) == _service_pid(service)
    assert executor.run(os.getenv, LIBRARY_VARIABLE) is None


def test_two_identical_copies_share_one_worker(
    service: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = []
    for name in ("first", "second"):
        monkeypatch.setenv(LIBRARY_VARIABLE, str(_copy(tmp_path / name, "same")))
        answers.append(executor.run(check_matching, "none", None, 1))
    assert answers[0] == answers[1]
    assert answers[0][0] == "same"


def test_an_edited_copy_gets_a_fresh_worker_and_the_old_one_retires(
    service: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = _copy(tmp_path / "copy", "before")
    monkeypatch.setenv(LIBRARY_VARIABLE, str(copy))
    word, old = executor.run(check_matching, "none", None, 1)
    assert word == "before"
    _copy(copy, "after")
    word, new = executor.run(check_matching, "none", None, 1)
    assert word == "after"
    assert new != old
    assert _gone(old)


def test_a_copy_that_does_not_import_fails_naming_its_file(
    service: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = _copy(tmp_path / "copy", "unused")
    broken = copy / "langslice" / "engines" / "spomialign_fit" / "api.py"
    broken.write_text("def _check_matching(:\n", encoding="utf-8")
    monkeypatch.setenv(LIBRARY_VARIABLE, str(copy))
    with pytest.raises(executor.LibraryCopyError) as raised:
        executor.run(check_matching, "none", None, 1)
    assert str(broken.resolve()) in str(raised.value)


def test_a_process_running_a_copy_finds_the_releases_service(tmp_path: Path) -> None:
    copy = _copy(tmp_path / "copy", "unused")
    found = subprocess.run(
        [
            sys.executable,
            "-c",
            "from langslice.runtime.processes import build; print(build())",
        ],
        capture_output=True,
        text=True,
        env=child_environment({LIBRARY_VARIABLE: str(copy)}),
        check=True,
    )
    assert found.stdout.strip() == build()
