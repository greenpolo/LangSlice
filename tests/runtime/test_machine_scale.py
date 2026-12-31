"""Caches and thread pools grow with the machine: by the memory free now and by cores, never
below the base."""

from __future__ import annotations

from unittest import mock

from langslice.runtime import machine


def test_memory_steps_scale_the_base_and_never_shrink_it() -> None:
    for gib, scaled in ((128.0, 32), (8.0, 8), (4096.0, 8 * machine.SCALE.max_steps), (None, 8)):
        with mock.patch.object(machine, "free_memory_gib", return_value=gib):
            assert machine.memory_scaled(8) == scaled


def test_a_share_of_memory_is_of_the_free_memory_and_of_a_stated_size_when_unknown() -> None:
    with mock.patch.object(machine, "free_memory_gib", return_value=8.0):
        assert machine.memory_share_bytes(0.5) == 4 * machine.GIB
        assert machine.memory_share_bytes(0.0625) == machine.GIB // 2
    with mock.patch.object(machine, "free_memory_gib", return_value=None):
        assert machine.memory_share_bytes(0.5) == int(machine.SCALE.unknown_gib * machine.GIB / 2)


def test_io_threads_follow_the_cores_up_to_the_cap() -> None:
    with mock.patch.dict("os.environ", {machine.CORES_VARIABLE: "64"}):
        assert machine.io_threads() == machine.SCALE.max_io_threads
    with mock.patch.dict("os.environ", {machine.CORES_VARIABLE: "4"}):
        assert machine.io_threads() == 4


def test_the_machine_memory_is_read_from_the_system() -> None:
    assert machine.memory_gib() > 0.0
    free = machine.free_memory_gib()
    assert free is not None and 0.0 < free <= machine.memory_gib()
