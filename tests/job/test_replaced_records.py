"""A write that replaces a section's deformation deletes the replaced record's folder, unless a
review snapshot still names it; opening a job folder deletes nothing; and an export skips the
one section whose deformation record cannot be read."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import langslice
from langslice.cli.job.calls import execute
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS, place_affine, slab_job

SECTION = "s0.png"


def bend(job: Any, shift: float) -> Path:
    """Write SECTION a deformation *shift* pixels off its linear placement; its record folder."""
    section = job.section(SECTION)
    assert job.write([section.deformation_from(section.native_xy(warp="linear") + shift)]).ok
    return record_folder(job)


def record_folder(job: Any) -> Path:
    """The folder of SECTION's applied deformation record."""
    key = job.section(SECTION).deformation.key[:24]
    return next(path for path in Path(job.folder).rglob(key) if path.is_dir())


def test_a_replaced_deformation_is_deleted_unless_a_review_snapshot_names_it() -> None:
    with slab_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        place_affine(job, [SECTION])
        first = bend(job, 0.5)
        snapshot = execute(str(job.folder), "snapshot", []).result["snapshot"]
        second = bend(job, 1.0)
        third = bend(job, 1.5)
        assert first.is_dir() and not second.exists() and third.is_dir()
        assert execute(str(job.folder), "put-back", [snapshot, SECTION]).ok
        assert record_folder(job) == first and not third.exists()
        assert job.write([job.section(SECTION).placed_at(POSITIONS[SECTION] + 0.05)]).ok
        assert job.section(SECTION).deformation is None and first.is_dir()


def test_opening_a_job_folder_deletes_nothing_in_it() -> None:
    with slab_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        place_affine(job, [SECTION])
        held = bend(job, 0.5)
        folder = Path(job.folder)
        (held.parent / "unnamed-record").mkdir()
        (held.parent / "unnamed-record" / "record.json").write_text("{}", encoding="utf-8")
        history = folder / "sections" / held.parent.parent.name / "history.jsonl"
        history.write_text('{"seq": 1, "step": 0, "by": "host"}\n', encoding="utf-8")
        before = {p: p.read_bytes() for p in (folder / "sections").rglob("*") if p.is_file()}
        with langslice.open_job(folder) as again:
            assert again.section(SECTION).deformation is not None
        with langslice.create_job(
            folder.parent,
            positions=POSITIONS,
            tasks=["transform", "nonlinear"],
            pixel_size_um=PIXEL_SIZE_UM,
        ) as resumed:
            assert resumed.section(SECTION).deformation is not None
        assert {path: path.read_bytes() for path in before} == before


def test_an_unreadable_deformation_skips_its_section_and_exports_the_rest() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION, "s1.png"])
        record = bend(job, 1.0) / "record.json"
        record.write_text(json.dumps({**json.loads(record.read_text("utf-8")), "version": -1}))
        with langslice.open_job(job.folder) as reopened:
            reply = reopened.export_maps(sections=[SECTION, "s1.png"])
        assert reply.written == ("s1.png",) and [row.id for row in reply.skipped] == [SECTION]
        assert "cannot be read" in reply.skipped[0].reason
