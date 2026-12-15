"""An export skips the one section whose deformation record cannot be read."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import langslice
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

pytestmark = pytest.mark.slow

BROKEN = "s0.png"
KEPT = "s1.png"


def test_an_unreadable_deformation_skips_its_section_and_exports_the_rest() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [BROKEN, KEPT])
        section = job.section(BROKEN)
        frame = section.frame()
        bent = frame.native_xy().copy()
        bent[..., 0] += 1.0
        assert job.write([section.deformation_from(bent, digest=frame.digest)]).ok
        folder = Path(job.folder)
        records = sorted(folder.rglob("record.json"))
        assert records
        for path in records:
            meta = json.loads(path.read_text(encoding="utf-8"))
            meta["version"] = -1
            path.write_text(json.dumps(meta), encoding="utf-8")
        with langslice.open_job(folder) as reopened:
            reply = reopened.export_maps(sections=[BROKEN, KEPT])
        assert reply["written"] == [KEPT]
        assert [row["id"] for row in reply["skipped"]] == [BROKEN]
        assert "cannot be read" in reply["skipped"][0]["reason"]
