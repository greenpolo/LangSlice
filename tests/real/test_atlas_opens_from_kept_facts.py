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

from tests.allen_plates import ATLAS_NAME, atlas_or_skip

pytestmark = pytest.mark.slow

SCRIPT = """
import hashlib, json, sys
from langslice.core.atlas.atlas import load_atlas

atlas = load_atlas(sys.argv[1])
print(json.dumps({
    "brainglobe": "brainglobe_atlasapi" in sys.modules,
    "facts": hashlib.sha256(atlas.facts.model_dump_json().encode()).hexdigest(),
    "count": len(atlas.structures),
    "shape": list(atlas.shape),
    "resolution": list(atlas.resolution),
    "parents": hashlib.sha256(json.dumps(sorted(atlas.ontology.parent.items())).encode())
    .hexdigest(),
    "template": hashlib.sha256(atlas.template[100].tobytes()).hexdigest(),
}))
"""


def opened(cache: Path) -> dict[str, object]:
    env = {**os.environ, "LANGSLICE_ATLAS_CACHE": str(cache)}
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT, ATLAS_NAME],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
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
