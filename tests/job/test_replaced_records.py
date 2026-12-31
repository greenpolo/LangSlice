"""A write that replaces a section's deformation deletes the replaced record's folder, unless a
review snapshot still names it; opening a job folder deletes nothing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import langslice
from langslice.job.changing.put_back import put_back
from langslice.job.looking.compare import save_snapshot
from langslice.verbs.handle import opened_behind
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS, place_affine, slab_job

SECTION = "s0.png"


def bend(job: Any, shift: float) -> Path:
    """Write SECTION a deformation *shift* pixels off its linear placement; its record folder."""
    section = job.section(SECTION)
    written = job.write([section.deformation_from(section.native_xy(warp="linear") + shift)])
    assert written.ok, written
    return record_folder(job)


def record_folder(job: Any) -> Path:
    """The folder of SECTION's applied deformation record."""
    held = job.section(SECTION).deformation
    assert held is not None
    return opened_behind(job).job.deformations.directory(SECTION, held.key)


def files(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file() and not path.name.endswith(".lock")
    }


def test_a_replaced_deformation_is_deleted_unless_a_review_snapshot_names_it() -> None:
    with slab_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        place_affine(job, [SECTION])
        first = bend(job, 0.5)
        snapshot = save_snapshot(opened_behind(job).job)
        second = bend(job, 1.0)
        assert first.is_dir() and second.is_dir()
        third = bend(job, 1.5)
        assert first.is_dir() and not second.exists() and third.is_dir()
        rows = put_back(opened_behind(job).job, snapshot, [SECTION])
        assert rows == [{"id": SECTION, "status": "ok"}]
        assert record_folder(job) == first
        assert not third.exists()
        moved = job.write([job.section(SECTION).placed_at(POSITIONS[SECTION] + 0.05)])
        assert moved.ok and job.section(SECTION).deformation is None
        assert first.is_dir()


def test_opening_a_job_folder_deletes_nothing_in_it() -> None:
    with slab_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        place_affine(job, [SECTION])
        held = bend(job, 0.5)
        folder = Path(job.folder)
        unnamed = held.parent / "unnamed-record"
        unnamed.mkdir()
        (unnamed / "record.json").write_text("{}", encoding="utf-8")
        history = folder / "sections" / held.parent.parent.name / "history.jsonl"
        history.write_text('{"seq": 1, "step": 0, "by": "host"}\n', encoding="utf-8")
        before = files(folder)
        with langslice.open_job(folder) as again:
            assert again.section(SECTION).deformation is not None
        with langslice.create_job(
            folder.parent,
            positions=POSITIONS,
            tasks=["transform", "nonlinear"],
            pixel_size_um=PIXEL_SIZE_UM,
        ) as resumed:
            assert resumed.section(SECTION).deformation is not None
        after = files(folder)
        assert set(before) <= set(after)
        kept = {name: data for name, data in before.items() if name.startswith("sections/")}
        assert {name: after[name] for name in kept} == kept
