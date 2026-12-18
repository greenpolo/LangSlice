"""An agent's own library copy: the launch prompt names it, and submit writes its diff."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

import langslice
from langslice.job.folder.opening import read_spec
from langslice.job.job import Job
from langslice.job.library_patch import LIBRARY_ENV, SUBPACKAGES, library_patch, release_root
from langslice.job.submit import submit
from langslice.verbs.descriptions.door_text import folder_slots, scripting
from langslice.verbs.jobs import create
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM


def held_job(images: Path) -> Job:
    with langslice.create_job(
        images,
        pixel_size_um=PIXEL_SIZE_UM,
        preprocess="none",
        tasks=["position", "transform"],
        atlas_loader=lambda _name: AllenSlab(),
    ) as made:
        folder = Path(made.folder)
    return create(read_spec(folder), folder=folder, atlas_loader=lambda _name: AllenSlab()).job


def copy_of_release(into: Path) -> Path:
    root = into / "langslice"
    for name in SUBPACKAGES:
        shutil.copytree(
            release_root() / name, root / name, ignore=shutil.ignore_patterns("__pycache__")
        )
    return root


def test_the_prompt_names_the_copy_only_when_there_is_one() -> None:
    slots = {
        **folder_slots("F", "B"),
        "python": "py",
        "machine": "a GPU",
        "slots": 2,
        "library": "C:/agent/library",
    }
    for several in (False, True):
        without = scripting(several=several).format(**slots)
        with_copy = scripting(several=several, library=True).format(**slots)
        assert "C:/agent/library" not in without
        assert "built and extended by agents doing this same task before you" in with_copy
        assert "`C:/agent/library`" in with_copy
        assert "next import and your next fit" in with_copy
        assert "shared GPU queue, the window and how results are saved" in with_copy
        assert "test" not in with_copy.split("C:/agent/library", 1)[1].split("\n", 1)[0]


def test_submit_writes_the_diff_of_the_copy_against_the_release(
    images: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = copy_of_release(tmp_path / "library")
    changed = root / "core" / "refusal.py"
    changed.write_text(changed.read_text(encoding="utf-8") + "\nAGENT_EDIT = 1\n", encoding="utf-8")
    (root / "engines" / "agent_new.py").write_text("X = 1\n", encoding="utf-8")
    (root / "verbs" / "jobs.py").unlink()
    monkeypatch.setenv(LIBRARY_ENV, str(tmp_path / "library"))
    job = held_job(images)
    try:
        submit(job, summary="done")
        patch = (job.layout.logs_dir / "library.patch").read_text(encoding="utf-8")
    finally:
        job.close()
    assert "b/langslice/core/refusal.py" in patch and "+AGENT_EDIT = 1" in patch
    assert "b/langslice/engines/agent_new.py" in patch
    assert "a/langslice/verbs/jobs.py" in patch


def test_submit_writes_an_empty_patch_for_an_untouched_copy(
    images: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy_of_release(tmp_path / "library")
    monkeypatch.setenv(LIBRARY_ENV, str(tmp_path / "library"))
    job = held_job(images)
    try:
        submit(job, summary="done")
        assert (job.layout.logs_dir / "library.patch").read_text(encoding="utf-8") == ""
    finally:
        job.close()


def test_submit_without_a_copy_writes_no_patch(
    images: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(LIBRARY_ENV, raising=False)
    job = held_job(images)
    try:
        submit(job, summary="done")
        assert not (job.layout.logs_dir / "library.patch").exists()
    finally:
        job.close()


def test_a_broken_copy_never_fails_submit(
    images: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(LIBRARY_ENV, str(tmp_path / "missing"))
    job = held_job(images)
    try:
        assert submit(job, summary="done").summary == "done"
    finally:
        job.close()


def test_a_submit_through_the_mcp_server_finds_the_copy_recorded_at_launch(
    images: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langslice.job.library_copy import record_copy

    root = copy_of_release(tmp_path / "library")
    (root / "__init__.py").write_text("", encoding="utf-8")
    changed = root / "core" / "refusal.py"
    changed.write_text(changed.read_text(encoding="utf-8") + "\nAGENT_EDIT = 1\n", encoding="utf-8")
    monkeypatch.delenv(LIBRARY_ENV, raising=False)
    job = held_job(images)
    try:
        record_copy(job.folder, tmp_path / "library")
        submit(job, summary="done")
        patch = (job.layout.logs_dir / "library.patch").read_text(encoding="utf-8")
    finally:
        job.close()
    assert "+AGENT_EDIT = 1" in patch


def test_a_file_without_a_last_newline_keeps_the_patch_applicable(tmp_path: Path) -> None:
    release, copy = tmp_path / "release", tmp_path / "copy"
    for root in (release, copy):
        (root / "core").mkdir(parents=True)
    (release / "core" / "a.py").write_text("A = 1\n", encoding="utf-8")
    (copy / "core" / "a.py").write_text("A = 2", encoding="utf-8")
    (copy / "core" / "b.py").write_text("B = 1", encoding="utf-8")
    lines = library_patch(copy, release).splitlines()
    assert lines.count("\\ No newline at end of file") == 2
    assert "+A = 2" in lines and "--- /dev/null" in lines and "+B = 1" in lines
