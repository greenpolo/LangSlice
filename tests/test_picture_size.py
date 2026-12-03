"""One picture size for every tool that answers with a picture.

Where a job lets the agent size its pictures (``image_resolution`` ``auto``),
every tool that can answer with one takes the same optional ``resolution``,
declared once; the size a call asks for reaches every picture the call draws,
whichever tool draws it; a job with a fixed size offers no such argument.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image

import langslice
from langslice.core.pictures.sizes import PICTURE_EDGES, asked_edge, picture_edge
from langslice.doors.tools.toolbox import enabled
from langslice.job.settings.spec import JobSpec
from langslice.tools.descriptions.description import (
    PICTURE_SIZE,
    PICTURE_SIZE_NAME,
    DescriptionFacts,
)
from langslice.tools.descriptions.render import declaration
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS

FIRST = next(iter(POSITIONS))
ALWAYS_DRAW = {"look", "zoom", "grep_atlas_view", "mark_damage", "landmark_triangulation"}
OPENING_STRIP = {"show_stack"}
ASKED = 300


def spec_of_every_task() -> JobSpec:
    return JobSpec(
        image_folder=".",
        atlas="allen_mouse_25um",
        tasks=["position", "transform", "nonlinear"],
    )


def draws(name: str, facts: DescriptionFacts) -> bool:
    return name in ALWAYS_DRAW or "view" in declaration(name, facts).signature.parameters


def widths(reply: dict[str, Any]) -> set[int]:
    files = [
        Path(entry["path"])
        for entry in reply["artifacts"]
        if str(entry.get("path", "")).endswith(".jpg")
    ]
    return {Image.open(file).size[0] for file in files}


def test_every_tool_that_draws_takes_the_one_size_where_the_job_offers_it() -> None:
    spec = spec_of_every_task()
    sized = DescriptionFacts.from_spec(spec, auto=True, door="mcp")
    fixed = DescriptionFacts.from_spec(spec, auto=False, door="mcp")
    drawing = [name for name in enabled(spec, scripting=False) if draws(name, sized)]
    assert len(drawing) > len(ALWAYS_DRAW)
    for name in drawing:
        offered = declaration(name, sized)
        parameter = offered.signature.parameters.get(PICTURE_SIZE_NAME)
        assert parameter is not None, name
        assert parameter.default == PICTURE_SIZE.default, name
        assert "long edge" in offered.arguments[PICTURE_SIZE_NAME].lower(), name
        assert PICTURE_SIZE_NAME not in declaration(name, fixed).signature.parameters, name
    for name in set(enabled(spec, scripting=False)) - set(drawing) - OPENING_STRIP:
        assert PICTURE_SIZE_NAME not in declaration(name, sized).signature.parameters, name


def test_the_size_a_call_asks_for_is_held_only_while_the_call_draws() -> None:
    fixed = SimpleNamespace(settings=SimpleNamespace(picture_level="low"))
    sized = SimpleNamespace(settings=SimpleNamespace(picture_level="auto"))
    assert picture_edge(fixed) == PICTURE_EDGES["low"][1]
    assert picture_edge(sized) == PICTURE_EDGES["auto"][1]
    with asked_edge(ASKED):
        assert picture_edge(fixed) == ASKED
        assert picture_edge(sized) == ASKED
    assert picture_edge(sized) == PICTURE_EDGES["auto"][1]


def test_tools_whose_bodies_never_name_the_size_draw_at_it(images: Path) -> None:
    moved = {"sections": [{"id": FIRST, "rotation_deg": 2.0}]}
    with langslice.create_job(
        images,
        pixel_size_um=PIXEL_SIZE_UM,
        preprocess="none",
        tasks=["position", "transform", "nonlinear"],
        image_resolution="auto",
    ) as job:
        placed = [{"id": name, "position_mm": at} for name, at in POSITIONS.items()]
        assert job.position_sections(sections=placed, view=False)["status"] == "ok"
        default = widths(job.interactive_transform(**moved))
        asked = widths(job.interactive_transform(**moved, resolution=ASKED))
        fitted = widths(job.elastix_affine(sections=[FIRST], resolution=ASKED))
        picture = job.look(mode="overlay", sections=[FIRST])["pictures"][0]["id"]
        zoomed = widths(job.zoom(box=[10, 10, 120, 120], picture=picture, resolution=ASKED))
    assert asked == {ASKED}
    assert fitted == {ASKED}
    assert zoomed == {ASKED}
    assert default and default != {ASKED}
