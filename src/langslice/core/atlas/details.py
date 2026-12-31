"""BrainGlobe's own description of each atlas, for the job statement
(``packaging/refresh_atlas_details.py`` refreshes the file)."""

from __future__ import annotations

import json
from pathlib import Path

DETAILS_FILE = Path(__file__).with_name("brainglobe_atlas_details.json")


def descriptions() -> dict[str, str]:
    """Every atlas BrainGlobe's page describes, by name, with its paragraph."""
    try:
        return dict(json.loads(DETAILS_FILE.read_text(encoding="utf-8"))["atlases"])
    except (OSError, ValueError, KeyError):
        return {}
