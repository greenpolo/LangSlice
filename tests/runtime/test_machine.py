"""The machine: caches grow with the free memory and threads with the cores, never below the
base; scratch folders take their parent's permissions (Elastix's "Access is denied" in a
sandbox) and go with what they hold."""

from __future__ import annotations

from pathlib import Path
from typing import NoReturn
from unittest import mock

import pytest

from langslice.runtime import machine
from langslice.runtime.files import scratch_folder


def test_caches_and_threads_scale_with_the_machine_and_never_shrink() -> None:
    for gib, scaled in ((128.0, 32), (8.0, 8), (4096.0, 8 * machine.SCALE.max_steps), (None, 8)):
        with mock.patch.object(machine, "free_memory_gib", return_value=gib):
            assert machine.memory_scaled(8) == scaled
            share = machine.SCALE.unknown_gib if gib is None else gib
            assert machine.memory_share_bytes(0.5) == int(share * machine.GIB / 2)
    for cores, threads in (("64", machine.SCALE.max_io_threads), ("4", 4)):
        with mock.patch.dict("os.environ", {machine.CORES_VARIABLE: cores}):
            assert machine.io_threads() == threads
    free = machine.free_memory_gib()
    assert free is not None and 0.0 < free <= machine.memory_gib()


def _fill_and_fail(made: Path) -> NoReturn:
    (made / "inside").mkdir()
    (made / "inside" / "file.txt").write_text("x", encoding="utf-8")
    raise RuntimeError


def test_a_scratch_folder_is_new_writable_and_gone_after_even_on_an_error(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError), scratch_folder("langslice-test-", tmp_path) as made:
        _fill_and_fail(made)
    assert made.parent == tmp_path and made.name.startswith("langslice-test-")
    assert not made.exists()
    with scratch_folder("t-", tmp_path) as first, scratch_folder("t-", tmp_path) as second:
        assert first != second
