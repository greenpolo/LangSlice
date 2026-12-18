"""The installed ``allen_mouse_25um`` opened by two processes one after the other: the first
loads it through BrainGlobe and keeps its facts in the atlas cache, the second reads the same
atlas from them without importing ``brainglobe_atlasapi``. It reads the installed atlas, so it
runs with the real-atlas tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.real_brain import ATLAS_NAME, atlas_or_skip

pytestmark = pytest.mark.slow

SCRIPT = """
import hashlib, json, sys
from langslice.core.atlas.load import load_atlas
from langslice.core.atlas.ontology import ontology_of

atlas = load_atlas(sys.argv[1])
tree = ontology_of(atlas)
print(json.dumps({
    "brainglobe": "brainglobe_atlasapi" in sys.modules,
    "name": atlas.atlas_name,
    "orientation": atlas.orientation,
    "resolution": list(atlas.resolution),
    "shape": list(atlas.shape),
    "metadata": hashlib.sha256(json.dumps(atlas.metadata, sort_keys=True).encode()).hexdigest(),
    "regions": hashlib.sha256(
        json.dumps([sorted(record.items()) for record in atlas.structures.values()]).encode()
    ).hexdigest(),
    "count": len(atlas.structures),
    "parents": hashlib.sha256(json.dumps(sorted(tree.parent.items())).encode()).hexdigest(),
    "references": list(atlas.additional_references),
}))
"""


def opened(cache: Path) -> dict[str, object]:
    env = {
        **os.environ,
        "LANGSLICE_ATLAS_CACHE": str(cache),
        "LANGSLICE_ATLAS_SKIP_LATEST_CHECK": "1",
    }
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT, ATLAS_NAME],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_a_second_process_opens_the_same_atlas_without_brainglobe(tmp_path: Path) -> None:
    real = atlas_or_skip()

    first = opened(tmp_path / "atlas-cache")
    second = opened(tmp_path / "atlas-cache")

    assert first.pop("brainglobe") is True
    assert second.pop("brainglobe") is False
    assert second == first
    assert second["count"] == len(real.structures)
    assert second["shape"] == list(real.shape)
    assert second["resolution"] == list(real.resolution)
