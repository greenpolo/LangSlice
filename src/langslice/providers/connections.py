"""Where the ``openai-oauth`` login is kept.

What each provider is (label, credential, models, prices) is the table in
:mod:`langslice.providers.table`.
"""

from __future__ import annotations

import os
from pathlib import Path


def openai_oauth_credentials_path() -> Path:
    """The ``openai-oauth`` login file (``langslice login`` writes it, mode
    600): ``LANGSLICE_OPENAI_AUTH`` when set (another account for one
    process), else ``~/.langslice/openai_auth.json``. Read at call time."""
    override = os.environ.get("LANGSLICE_OPENAI_AUTH", "").strip()
    return (
        Path(override).expanduser()
        if override
        else (Path.home() / ".langslice" / "openai_auth.json")
    )


__all__ = ["openai_oauth_credentials_path"]
