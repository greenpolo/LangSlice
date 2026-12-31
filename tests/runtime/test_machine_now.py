"""The ``machine`` tool's sample is taken in the caller, and its GPU and process readings are
read as ``nvidia-smi`` gives them."""

from __future__ import annotations

from unittest import mock

from langslice.job.looking.machine import idle_gpu_holders
from langslice.runtime import monitor


def test_one_sample_is_taken_here() -> None:
    with mock.patch.object(monitor, "_nvidia", return_value=[]):
        found = monitor.machine_now()
    assert set(found) == {"now"}
    now = found["now"]
    assert {"time", "gpus", "cpu_pct", "cores", "memory_used_gb", "disks", "processes"} <= set(now)
    assert now["gpus"] == []
    assert all({"pid", "memory_gb", "cpu_pct", "on_gpu", "job"} <= set(p) for p in now["processes"])


def test_machine_names_idle_processes_holding_gpu_memory() -> None:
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
        (gpu,), _ = monitor.gpus()
    assert gpu["memory_used_gb"] is None
    assert gpu["memory_total_gb"] == round(32607 / 1024, 2)
