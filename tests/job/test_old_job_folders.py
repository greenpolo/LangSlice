"""A job folder whose state is the one ``state.json`` of LangSlice 0.3 opens: its first save
writes ``stack.json`` and the section files beside it and leaves ``state.json`` as it was. A
state or job file older than 0.3.0 is refused, and the refusal says to start a new job.

``tests/data/old_folders`` holds two job folders as LangSlice wrote them, moved here from where
they were made: ``state_json_v10`` by LangSlice 0.3.0 (its state in ``state.json``) and
``stack_json_v11`` by the code of 318d3f5 (``stack.json`` and the section files), each on the
three sections of the Allen slab, placed at cutting angles, two with a transform, one of those
with a deformation, one flipped and turned and marked damaged. Beside each, ``<folder>.json``
holds what the code that made it read of each section: position, angles, orientation, damage,
the linear map and the whole native map (deformation included) on a grid of every ``stride``-th
pixel."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import langslice
from langslice.job.folder.layout import JOB_FORMAT_VERSION, JobLayout, read_job_file
from langslice.job.stack_files import (
    FORMAT_KEY,
    OLD_STATE_VERSION,
    SECTION_FILE,
    STACK_FILE,
    stack_to_json,
    stored_stack,
)
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS, state_json

OLD_SECTION = next(iter(POSITIONS))
OLD_FOLDERS = Path(__file__).resolve().parents[1] / "data" / "old_folders"
RECORDED = ("state_json_v10", "stack_json_v11")
MAP_TOLERANCE_PX = 1e-6


def make_job(images: Path) -> Path:
    """Position the slab job's sections, then close the job."""
    with langslice.create_job(images, pixel_size_um=PIXEL_SIZE_UM, tasks=["position"]) as job:
        assert job.write([job.section(name).placed_at(mm) for name, mm in POSITIONS.items()]).ok
        return Path(job.folder)


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def made_old(folder: Path, version: int = OLD_STATE_VERSION) -> Path:
    """*folder* as LangSlice 0.3 left it: its whole state in ``state.json``, no state files."""
    state = stored_stack(folder)
    assert state is not None
    old = folder / "state.json"
    old.write_text(json.dumps({FORMAT_KEY: version, **stack_to_json(state)}), encoding="utf-8")
    (folder / STACK_FILE).unlink()
    for held in (folder / "sections").glob(f"*/{SECTION_FILE}"):
        held.unlink()
    return old


def test_an_old_state_file_opens_and_its_first_save_writes_the_new_files(images: Path) -> None:
    folder = make_job(images)
    before = state_json(folder)
    old = made_old(folder)
    kept = old.read_bytes()
    with langslice.open_job(folder) as job:
        assert job.section(OLD_SECTION).position_mm == pytest.approx(POSITIONS[OLD_SECTION])
        assert job.write([job.section(OLD_SECTION).placed_at(0.2)]).ok
    assert old.read_bytes() == kept
    assert (folder / STACK_FILE).is_file()
    assert len(list((folder / "sections").glob(f"*/{SECTION_FILE}"))) == len(POSITIONS)
    after = state_json(folder)
    rows = {row["id"]: row for row in after["slices"]}
    assert rows[OLD_SECTION]["position_mm"] == pytest.approx(0.2)
    untouched = [row for row in before["slices"] if row["id"] != OLD_SECTION]
    assert all(rows[row["id"]] == row for row in untouched)
    old.write_text("{}", encoding="utf-8")
    assert state_json(folder) == after


def test_a_setting_an_older_langslice_wrote_is_left_out(images: Path) -> None:
    folder = make_job(images)
    held = read(folder / "job.json")
    held["spec"]["agent_model"] = "an old setting"
    (folder / "job.json").write_text(json.dumps(held), encoding="utf-8")
    with langslice.open_job(folder) as job:
        assert job.status()["status"] == "ok"


def test_an_older_state_format_is_refused_with_what_to_do(images: Path) -> None:
    folder = make_job(images)
    made_old(folder, OLD_STATE_VERSION - 1)
    with pytest.raises(ValueError, match="older than 0.3.0.*Start a new job"):
        stored_stack(folder)


def test_a_newer_state_format_is_refused(images: Path) -> None:
    folder = make_job(images)
    top = folder / STACK_FILE
    top.write_text(json.dumps({**read(top), FORMAT_KEY: 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="newer LangSlice"):
        stored_stack(folder)


def test_an_older_job_file_is_refused_with_what_to_do(images: Path) -> None:
    folder = make_job(images)
    layout = JobLayout(folder, images)
    current = read_job_file(layout)
    assert current is not None and current["format_version"] == JOB_FORMAT_VERSION
    layout.job_file.write_text(
        json.dumps({**read(layout.job_file), "format_version": JOB_FORMAT_VERSION - 1}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="older than 0.3.0.*Start a new job"):
        read_job_file(layout)


def sections_match(job: Any, expected: dict[str, Any]) -> None:
    """Every section of *job* is where the code that made the folder read it."""
    stride = int(expected["stride"])
    held = expected["sections"]
    assert [section.id for section in job.sections] == list(held)
    for section in job.sections:
        want = held[section.id]
        assert section.position_mm == pytest.approx(want["position_mm"])
        assert section.angles == pytest.approx(tuple(want["angles"]))
        assert (section.flip, section.rotation_deg) == (want["flip"], want["rotation_deg"])
        assert list(section.damaged_regions) == want["damaged_regions"]
        assert (section.affine is not None) is want["transform"]
        assert (section.deformation is not None) is want["deformation"]
        assert np.allclose(section.fixed_to_moving, want["fixed_to_moving"], atol=1e-9)
        mapped = np.asarray(section.native_xy())[::stride, ::stride]
        assert np.abs(mapped - np.asarray(want["native_xy"])).max() < MAP_TOLERANCE_PX


@pytest.mark.parametrize("name", RECORDED)
def test_a_recorded_old_job_folder_opens_with_its_placements_and_deformation(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    expected = read(OLD_FOLDERS / f"{name}.json")
    images = tmp_path / name
    shutil.copytree(OLD_FOLDERS / name, images)
    folder = images / "langslice"
    old = folder / "state.json"
    kept = old.read_bytes() if old.is_file() else None
    atlas = AllenSlab()
    with langslice.open_job(images, atlas_loader=lambda _name: atlas) as job:
        sections_match(job, expected)
        warped = next(section for section in job.sections if section.deformation is not None)
        assert warped.deformation is not None and warped.deformation.steps
        assert job.write([job.section(OLD_SECTION).placed_at(0.7)]).ok
    assert (folder / STACK_FILE).is_file()
    if kept is not None:
        assert old.read_bytes() == kept
    held = expected["sections"]
    moved = {key: 0.7 if key == OLD_SECTION else held[key]["position_mm"] for key in held}
    with langslice.open_job(images, atlas_loader=lambda _name: atlas) as again:
        assert {section.id: section.position_mm for section in again.sections} == pytest.approx(
            moved
        )
        assert [section.deformation is not None for section in again.sections] == [
            held[key]["deformation"] for key in held
        ]
