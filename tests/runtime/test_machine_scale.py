"""Caches and thread pools grow with the machine: by memory steps, GPU memory
steps and cores, never below the base."""

from __future__ import annotations

from unittest import mock

from langslice.runtime import machine


def test_memory_steps_scale_the_base_and_never_shrink_it() -> None:
    with mock.patch.object(machine, "memory_gib", return_value=128.0):
        machine.memory_scaled.cache_clear()
        assert machine.memory_scaled(8) == 32
    with mock.patch.object(machine, "memory_gib", return_value=8.0):
        machine.memory_scaled.cache_clear()
        assert machine.memory_scaled(8) == 8
    with mock.patch.object(machine, "memory_gib", return_value=4096.0):
        machine.memory_scaled.cache_clear()
        assert machine.memory_scaled(8) == 8 * machine.SCALE.max_steps
    machine.memory_scaled.cache_clear()


def test_gpu_steps_and_io_threads_follow_the_hardware() -> None:
    with mock.patch.object(machine, "first_gpu", return_value=("GPU", 32.0)):
        machine.gpu_scaled.cache_clear()
        assert machine.gpu_scaled(3) == 6
    with mock.patch.object(machine, "first_gpu", return_value=(None, 0.0)):
        machine.gpu_scaled.cache_clear()
        assert machine.gpu_scaled(3) == 3
    machine.gpu_scaled.cache_clear()
    with mock.patch.dict("os.environ", {machine.CORES_VARIABLE: "64"}):
        assert machine.io_threads() == machine.SCALE.max_io_threads
    with mock.patch.dict("os.environ", {machine.CORES_VARIABLE: "4"}):
        assert machine.io_threads() == 4
