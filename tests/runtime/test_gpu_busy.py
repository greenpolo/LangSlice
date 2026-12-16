"""A GPU turn taken while the GPU is busy warns with how busy it is, and a
process warns once in a while, not at every turn."""

from __future__ import annotations

from dataclasses import replace
from unittest import mock

from langslice.runtime import monitor


def test_a_busy_gpu_warns_once_with_its_memory_and_use() -> None:
    with (
        mock.patch.object(monitor, "gpu_use", return_value=(30.5, 32.0, 0.97)),
        mock.patch.object(monitor, "_LAST_NOTE", [-float("inf")]),
        mock.patch.object(monitor, "_LAST_CHECK", [-float("inf")]),
        mock.patch.object(monitor, "BUSY_GPU", replace(monitor.BUSY_GPU, check_s=0.0)),
    ):
        note = monitor.busy_note()
        assert "30.5 of 32.0 GB" in note and "97% in use" in note and "Elastix" in note
        assert monitor.busy_note() == ""


def test_a_quiet_gpu_says_nothing() -> None:
    with (
        mock.patch.object(monitor, "gpu_use", return_value=(4.0, 32.0, 0.3)),
        mock.patch.object(monitor, "_LAST_NOTE", [-float("inf")]),
        mock.patch.object(monitor, "_LAST_CHECK", [-float("inf")]),
    ):
        assert monitor.busy_note() == ""


def test_the_use_is_read_from_the_first_gpus_sample() -> None:
    row = {"use_pct": 97.0, "memory_used_gb": 30.5, "memory_total_gb": 32.0}
    with mock.patch.object(monitor, "_gpu_rows", return_value=[row]):
        assert monitor.gpu_use() == (30.5, 32.0, 0.97)
    with mock.patch.object(monitor, "_gpu_rows", return_value=[]):
        assert monitor.gpu_use() is None


def test_machine_names_idle_processes_holding_gpu_memory() -> None:
    from langslice.job.looking.machine import idle_gpu_holders

    now = {
        "processes": [
            {"pid": 1, "gpu_gb": 12.0, "cpu_pct": 0.0, "job": "J1", "command": "python a.py"},
            {"pid": 2, "gpu_gb": 9.0, "cpu_pct": 80.0, "job": "J2", "command": "python b.py"},
            {"pid": 3, "gpu_gb": None, "cpu_pct": 0.0, "job": None, "command": "x"},
        ]
    }
    assert [row["pid"] for row in idle_gpu_holders(now)] == [1]


def test_an_absurd_memory_reading_is_dropped() -> None:
    row = ["0", "RTX", "0", str(2**44), "32607", "18"]
    with mock.patch.object(monitor, "_nvidia", return_value=[row]):
        assert monitor.gpu_use() is None
