"""Many callers reaching the engine service at once all run in it, and only one service starts."""

from __future__ import annotations

import contextlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
import pytest

from langslice.runtime import executor


def test_thirty_callers_run_in_one_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(executor.FOLDER_VARIABLE, str(tmp_path))
    monkeypatch.setenv("LANGSLICE_SLOTS_FOLDER", str(tmp_path / "slots"))
    monkeypatch.setenv(executor.SWITCH_VARIABLE, "on")
    callers = 30
    try:
        with ThreadPoolExecutor(callers) as pool:
            found = list(pool.map(lambda _: executor.run(os.getpid), range(callers)))
        addresses = list(tmp_path.glob("address-*.json"))
        assert len(addresses) == 1
        service = json.loads(addresses[0].read_text(encoding="utf-8"))["pid"]
        assert found == [service] * callers
    finally:
        for address in tmp_path.glob("address-*.json"):
            pid = json.loads(address.read_text(encoding="utf-8"))["pid"]
            with contextlib.suppress(psutil.NoSuchProcess):
                psutil.Process(pid).kill()
