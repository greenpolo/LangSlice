"""A job folder written before ``trace_borders`` left still opens.

Such a folder is at state format 6 and job format 1: every section row and
history line carries a ``border_trace`` (null unless the section was traced),
the settings carry ``nonlinear.provider`` and ``nonlinear.image_model``, and a
job that traced names ``trace_borders`` in ``enabled`` and keeps the image
model's profile in ``job.json``. The folder here is one this LangSlice wrote,
with those keys put back.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import langslice
from langslice.job.folder.layout import JOB_FORMAT_VERSION, JobLayout, read_job_file
from langslice.job.state_file import STATE_FORMAT_VERSION
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS

TRACED = "s1.png"
TRACE = {
    "id": TRACED,
    "geometry_fingerprint": "0" * 64,
    "status": "ok",
    "provider": "openai-oauth",
    "model": "gpt-image-2.5-sunburst",
    "artifact_dir": "sections/s1/border_trace/abc/attempt_001",
    "attempt": 1,
    "raw_received": True,
}
PROFILE = {"provider": "openai-oauth", "model": None, "profile": "openai-oauth", "tested": True}


def make_job(images: Path) -> Path:
    """Position the slab job's sections and move one by hand, then close the job."""
    with langslice.create_job(
        images,
        pixel_size_um=PIXEL_SIZE_UM,
        preprocess="none",
        tasks=["position", "transform", "nonlinear"],
    ) as job:
        assert job.write([job.section(name).placed_at(mm) for name, mm in POSITIONS.items()]).ok
        assert job.write([job.section(TRACED).adjusted(rotate_deg=2.0)]).ok
        assert job.write([job.section(TRACED).adjusted(rotate_deg=1.0)]).ok
        return Path(job.folder)


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def old_settings(spec: dict[str, Any], provider: str) -> dict[str, Any]:
    settings = {
        **spec,
        "nonlinear": {**spec["nonlinear"], "provider": provider, "image_model": None},
    }
    if provider != "none":
        settings["enabled"] = [*spec.get("enabled", []), "trace_borders"]
    return settings


def as_written_before(folder: Path, *, traced: bool) -> None:
    """Put back what a LangSlice with ``trace_borders`` wrote in *folder*."""
    provider = "openai-oauth" if traced else "none"
    state_file = folder / "state.json"
    state = read(state_file)
    assert state["format_version"] == STATE_FORMAT_VERSION
    state["format_version"] = 6
    state["spec"] = old_settings(state["spec"], provider)
    for row in state["slices"]:
        row["border_trace"] = TRACE if traced and row["id"] == TRACED else None
    state_file.write_text(json.dumps(state), encoding="utf-8")
    job_file = folder / "job.json"
    record = read(job_file)
    assert record["format_version"] == JOB_FORMAT_VERSION
    record["format_version"] = 1
    record["spec"] = old_settings(record["spec"], provider)
    if traced:
        record["image_model"] = PROFILE
    job_file.write_text(json.dumps(record), encoding="utf-8")
    for history in folder.glob("sections/*/history.jsonl"):
        lines = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines()]
        for line in lines:
            line["format_version"] = 6
            line["border_trace"] = None
        history.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def test_a_traced_job_opens_without_its_trace_and_says_so_once(images: Path) -> None:
    folder = make_job(images)
    before = read(folder / "state.json")
    as_written_before(folder, traced=True)
    said: list[str] = []
    with langslice.open_job(folder, emit=said.append) as job:
        assert job.status()["status"] == "ok"
        assert "trace_borders" not in job.verbs
        held = next(entry for entry in job.section(TRACED).history if entry.held)
        assert job.section(TRACED).undo().written == [TRACED]
        assert job.write([held]).written == [TRACED]
    dropped = [line for line in said if "trace_borders" in line]
    assert len(dropped) == 1
    assert TRACED in dropped[0]
    assert "nonlinear.provider openai-oauth" in dropped[0]
    assert "enabled trace_borders" in dropped[0]
    after = read(folder / "state.json")
    assert after["format_version"] == STATE_FORMAT_VERSION
    assert all("border_trace" not in row for row in after["slices"])
    assert after["slices"] == before["slices"]
    held = read_job_file(JobLayout(folder))
    assert held is not None
    assert held["format_version"] == JOB_FORMAT_VERSION
    assert "image_model" not in held
    assert held["spec"]["nonlinear"] == before["spec"]["nonlinear"]
    assert "enabled" not in held["spec"]
    events = (folder / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    migrated = [json.loads(line) for line in events if '"migrated"' in line]
    assert [event["migrations"] for event in migrated] == [
        ["state_6_to_7", "state_7_to_8", "state_8_to_9", "state_9_to_10"]
    ]
    again: list[str] = []
    with langslice.open_job(folder, emit=again.append) as job:
        assert job.status()["status"] == "ok"
    assert not [line for line in again if "trace_borders" in line]


def test_an_untraced_job_opens_silently(images: Path) -> None:
    folder = make_job(images)
    before = read(folder / "state.json")
    as_written_before(folder, traced=False)
    said: list[str] = []
    with langslice.open_job(folder, emit=said.append) as job:
        assert job.status()["status"] == "ok"
        assert job.section(TRACED).undo().written
    assert not [line for line in said if "trace" in line or "image" in line.lower()]
    after = read(folder / "state.json")
    assert after["format_version"] == STATE_FORMAT_VERSION
    assert all("border_trace" not in row for row in after["slices"])
    assert after["spec"] == before["spec"]


def test_a_traced_job_resumes_and_its_settings_are_written_at_the_current_format(
    images: Path,
) -> None:
    folder = make_job(images)
    as_written_before(folder, traced=True)
    with langslice.create_job(
        images,
        pixel_size_um=PIXEL_SIZE_UM,
        preprocess="none",
        tasks=["position", "transform", "nonlinear"],
    ) as job:
        assert job.status()["status"] == "ok"
    record = read(folder / "job.json")
    assert record["format_version"] == JOB_FORMAT_VERSION
    assert "image_model" not in record
    assert "provider" not in record["spec"]["nonlinear"]
    assert "trace_borders" not in record["spec"].get("enabled", [])


def as_written_with_masks_and_plugins(folder: Path) -> None:
    """Put back the section ``masks`` of state format 9 and the ``plugins`` of job format 6."""
    state_file = folder / "state.json"
    state = read(state_file)
    state["format_version"] = 9
    state["spec"] = {**state["spec"], "plugins": ["a.b:tools"], "plugin_config": {}, "out": None}
    for row in state["slices"]:
        row["masks"] = {"tissue": {"path": "masks/tissue.png"}}
    state_file.write_text(json.dumps(state), encoding="utf-8")
    job_file = folder / "job.json"
    record = read(job_file)
    record["format_version"] = 6
    record["spec"] = {**record["spec"], "plugins": ["a.b:tools"], "plugin_config": {}, "out": None}
    job_file.write_text(json.dumps(record), encoding="utf-8")
    for history in folder.glob("sections/*/history.jsonl"):
        lines = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines()]
        for line in lines:
            line["format_version"] = 9
            line["masks"] = {}
        history.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def test_a_job_with_named_masks_and_plugins_opens_without_them(images: Path) -> None:
    folder = make_job(images)
    before = read(folder / "state.json")
    as_written_with_masks_and_plugins(folder)
    with langslice.open_job(folder) as job:
        assert job.status()["status"] == "ok"
        assert job.write([job.section(TRACED).adjusted(rotate_deg=1.0)]).ok
    after = read(folder / "state.json")
    assert after["format_version"] == STATE_FORMAT_VERSION
    assert all("masks" not in row for row in after["slices"])
    assert "plugins" not in after["spec"] and "out" not in after["spec"]
    assert [row["id"] for row in after["slices"]] == [row["id"] for row in before["slices"]]
    held = read_job_file(JobLayout(folder))
    assert held is not None
    assert held["format_version"] == JOB_FORMAT_VERSION
    assert "plugins" not in held["spec"]
    assert "plugin_config" not in held["spec"]
    events = (folder / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    migrated = [json.loads(line) for line in events if '"migrated"' in line]
    assert [event["migrations"] for event in migrated] == [["state_9_to_10"]]
