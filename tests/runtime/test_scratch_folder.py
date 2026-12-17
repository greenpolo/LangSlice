"""Engines' scratch folders take their parent's permissions (dogfood: Elastix "Access is denied"
in Astra's sandbox)."""

from __future__ import annotations

import subprocess
import sys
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


@pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")
def test_a_scratch_folder_inherits_its_parent_s_access_list_where_mkdtemp_does_not() -> None:
    import tempfile

    def inherits(path: Path) -> bool:
        shown = subprocess.run(["icacls", str(path)], capture_output=True, text=True, check=True)
        return "(I)" in shown.stdout

    with scratch_folder("langslice-test-") as made:
        assert inherits(made)
    with tempfile.TemporaryDirectory(prefix="langslice-test-") as owner_only:
        assert not inherits(Path(owner_only))
