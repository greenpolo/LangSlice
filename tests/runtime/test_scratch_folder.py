"""Engines' scratch folders take their parent's permissions (dogfood: Elastix "Access is denied"
in Astra's sandbox)."""

from __future__ import annotations

from pathlib import Path

import pytest

from langslice.runtime.files import scratch_folder


def test_a_scratch_folder_is_new_writable_and_gone_after_even_on_an_error(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError), scratch_folder("langslice-test-", tmp_path) as made:
        assert made.parent == tmp_path and made.name.startswith("langslice-test-")
        (made / "inside" / "file.txt").parent.mkdir()
        (made / "inside" / "file.txt").write_text("x", encoding="utf-8")
        raise RuntimeError
    assert not made.exists()
    with (
        scratch_folder("langslice-test-", tmp_path) as first,
        scratch_folder("langslice-test-", tmp_path) as second,
    ):
        assert first != second
