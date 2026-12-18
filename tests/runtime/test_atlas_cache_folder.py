"""Where the atlas cache is kept, by ``LANGSLICE_ATLAS_CACHE``."""

from __future__ import annotations

from pathlib import Path

import pytest

from langslice.core.atlas.disk_cache import ENV, cache_root

DEFAULT = Path.home() / ".langslice" / "atlas-cache"


@pytest.mark.parametrize(
    ("value", "folder"),
    [
        (None, DEFAULT),
        ("on", DEFAULT),
        ("ON", DEFAULT),
        ("1", DEFAULT),
        ("off", None),
        ("0", None),
        ("", None),
        ("some/folder", Path("some/folder")),
    ],
)
def test_the_cache_folder_is_the_one_the_setting_names(
    monkeypatch: pytest.MonkeyPatch, value: str | None, folder: Path | None
) -> None:
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert cache_root() == folder
