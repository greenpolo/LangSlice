"""A GPU turn taken while the GPU is busy warns with how busy it is, and a
process warns once in a while, not at every turn."""

from __future__ import annotations

from dataclasses import replace
from unittest import mock

from langslice.runtime import gpu


def test_a_busy_gpu_warns_once_with_its_memory_and_use() -> None:
    with (
        mock.patch.object(gpu, "gpu_use", return_value=(30.5, 32.0, 0.97)),
        mock.patch.object(gpu, "_LAST_NOTE", [-float("inf")]),
        mock.patch.object(gpu, "_LAST_CHECK", [-float("inf")]),
        mock.patch.object(gpu, "BUSY_GPU", replace(gpu.BUSY_GPU, check_s=0.0)),
    ):
        note = gpu.busy_note("cuda")
        assert "30.5 of 32.0 GB" in note and "97% in use" in note and "Elastix" in note
        assert gpu.busy_note("cuda") == ""
        assert gpu.busy_note("cpu") == ""


def test_a_quiet_gpu_says_nothing() -> None:
    with (
        mock.patch.object(gpu, "gpu_use", return_value=(4.0, 32.0, 0.3)),
        mock.patch.object(gpu, "_LAST_NOTE", [-float("inf")]),
        mock.patch.object(gpu, "_LAST_CHECK", [-float("inf")]),
    ):
        assert gpu.busy_note("cuda:0") == ""
