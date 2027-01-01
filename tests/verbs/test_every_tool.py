"""Every tool of a job runs on the Allen slab in the order a registration uses them, each with its
one effect on the job, and every tool that draws takes the one ``resolution``. The placements and
warps between the tools are a script's writes, so nothing is fitted: it is the net under a change
that removes or moves code."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import langslice
from langslice.verbs.events import TOOL_NAMES
from langslice.verbs.handle import JobHandle
from tests.refusals import refused
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS, place_affine

SECTIONS = list(POSITIONS)
FIRST = SECTIONS[0]
ASKED_PX = 300
ENDS = (((100, 100), (104, 102)), ((200, 120), (198, 123)), ((160, 150), (162, 154)))


def row(job: Any, name: str) -> dict[str, Any]:
    return next(entry for entry in job.status().rows if entry["id"] == name)


def widths(reply: Any) -> set[int]:
    assert reply.pictures and all(Path(shown.path).is_file() for shown in reply.pictures)
    return {Image.open(shown.path).size[0] for shown in reply.pictures}


def pairs(picture: int, ends: Any = ENDS) -> list[dict[str, Any]]:
    return [
        {
            "atlas": {"picture": picture, "x": atlas[0], "y": atlas[1]},
            "section": {"picture": picture, "x": section[0], "y": section[1]},
        }
        for atlas, section in ends
    ]


def test_every_tool_that_draws_takes_the_one_picture_size() -> None:
    for name in TOOL_NAMES:
        parameter = inspect.signature(getattr(JobHandle, name)).parameters.get("resolution")
        draws = name in {"look", "mark_damage", "set_landmarks", "landmark_triangulation"}
        assert (parameter is not None and parameter.default == 0) is draws, name


def test_every_tool_runs_on_the_allen_slab(images: Path) -> None:
    tasks = ["position", "transform", "nonlinear"]
    with langslice.create_job(images, pixel_size_um=PIXEL_SIZE_UM, tasks=tasks) as job:
        placed = [job.section(name).placed_at(mm) for name, mm in POSITIONS.items()]
        assert job.write(placed, angles=(1.0, -0.5)).ok
        rows = job.status().rows
        assert [(entry["id"], entry["position_mm"]) for entry in rows] == list(POSITIONS.items())
        assert job.status().cutting_angles_deg == {"pitch": 1.0, "yaw": -0.5}
        widths(job.look(mode="section", sections=SECTIONS))
        widths(job.look(mode="atlas", positions_mm=[0.1, 0.15], atlas_layers=["borders"]))
        widths(job.look(mode="planes", sections=[FIRST], positions_mm=[0.1]))
        assert widths(job.look(mode="overlay", sections=[FIRST], region="root")) != {ASKED_PX}
        asked = job.look(mode="overlay", sections=[FIRST], resolution=ASKED_PX)
        zoomed = job.look(
            mode="overlay", sections=[FIRST], zoom=[10, 10, 120, 120], resolution=ASKED_PX
        )
        assert widths(asked) == widths(zoomed) == {ASKED_PX}
        marked = job.mark_damage(section=FIRST, regions=["root"], note="tear", resolution=ASKED_PX)
        assert all(2 * ASKED_PX <= width <= 2.1 * ASKED_PX for width in widths(marked))
        assert job.section(FIRST).damaged_regions == ("root",) and row(job, FIRST)["damaged"]
        assert not any(job.section(name).damaged_regions for name in SECTIONS[1:])
        job.mark_damage(section=FIRST, regions=[])
        assert not job.section(FIRST).damaged_regions and not row(job, FIRST)["damaged"]
        assert job.section(FIRST).raster(long_edge=np.int64(64)).array.shape[1] == 64

        place_affine(job, SECTIONS)
        warps = []
        for name in SECTIONS:
            section = job.section(name)
            warps.append(section.deformation_from(section.native_xy(warp="linear") + 0.5))
        assert job.write(warps).ok
        picture = job.look(mode="overlay", sections=[FIRST]).pictures[0].number
        assert picture is not None
        two = job.set_landmarks(section=FIRST, pairs=pairs(picture, ENDS[:2]), view=False)
        assert [pair.id for pair in two.result.pairs] == ["L1", "L2"]
        every = job.set_landmarks(section=FIRST, pairs=pairs(picture))
        assert [pair.id for pair in every.result.pairs] == ["L1", "L2", "L3"]
        listed = job.set_landmarks(section=FIRST, view=False)
        assert not listed.result.written and len(listed.result.pairs) == 3
        with refused("a pair is its atlas and section endpoints, no more"):
            job.set_landmarks(section=FIRST, pairs=[{"id": "L1", **pairs(picture)[0]}])
        with refused("whole list"):
            job.set_landmarks(section=FIRST, delete=["L1"], view=False)
        widths(job.landmark_triangulation(section=FIRST))
        assert row(job, FIRST)["deformation"]["method"] == "landmark_triangulation"
        assert row(job, FIRST)["landmarks"] == {"total": 3, "stale": 0}
        cleared = job.set_landmarks(section=FIRST, delete=["all"], view=False)
        assert cleared.result.written and not cleared.result.pairs
        plain = job.look(mode="overlay", sections=[FIRST], warp="none").pictures[0]
        assert "deformation drawn" not in plain.caption
        reviewed = job.review_comments()
        assert reviewed.comments == () and reviewed.open == 0
        exported = job.export_maps(sections=[FIRST])
        assert exported.written == (FIRST,) and all(Path(path).is_file() for path in exported.files)
        assert (Path(job.folder) / "sections" / "s0" / "coords.tif").is_file()
        job.submit(summary="Every tool.", notes=[], interval_breaks=[])
        folder = Path(job.folder)
    events = (folder / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    called = {line["name"] for line in map(json.loads, events) if line["kind"] == "tool_end"}
    assert called >= set(TOOL_NAMES), sorted(set(TOOL_NAMES) - called)
    registration = json.loads((folder / "registration.json").read_text(encoding="utf-8"))
    assert registration["submitted"] is True and len(registration["sections"]) == len(POSITIONS)
