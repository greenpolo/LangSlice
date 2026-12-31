"""One picture size for every tool that answers with a picture.

Every tool that can answer with a picture takes the same optional ``resolution``;
where a job lets the agent size its pictures (``image_resolution`` ``auto``), the
size a call asks for reaches every picture the call draws, whichever tool draws it,
and a job with a fixed size says it did not use it.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from PIL import Image

import langslice
from langslice.core.pictures.sizes import PICTURE_EDGES, asked_edge, picture_edge
from langslice.verbs.replies import Reply
from langslice.verbs.tools import PICTURE_SIZE, TOOLS
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS

FIRST = next(iter(POSITIONS))
ALWAYS_DRAW = {"look", "zoom", "mark_damage", "landmark_triangulation"}
ASKED = 300


def draws(name: str) -> bool:
    return name in ALWAYS_DRAW or "view" in TOOLS[name].signature.parameters


def widths(reply: Reply) -> set[int]:
    files = [picture.path for picture in reply.pictures if picture.path is not None]
    return {Image.open(file).size[0] for file in files}


def test_every_tool_that_draws_takes_the_one_size() -> None:
    drawing = [name for name in TOOLS if draws(name)]
    assert set(drawing) >= ALWAYS_DRAW
    for name in drawing:
        parameter = TOOLS[name].signature.parameters.get(PICTURE_SIZE)
        assert parameter is not None and parameter.default == 0, name
        assert "long edge" in TOOLS[name].doc.split(f"{PICTURE_SIZE}:", 1)[1].lower(), name
    for name in set(TOOLS) - set(drawing):
        assert PICTURE_SIZE not in TOOLS[name].signature.parameters, name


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
    with langslice.create_job(
        images,
        pixel_size_um=PIXEL_SIZE_UM,
        tasks=["position", "transform", "nonlinear"],
        image_resolution="auto",
    ) as job:
        placed = [job.section(name).placed_at(at) for name, at in POSITIONS.items()]
        assert job.write(placed).ok
        default = widths(job.look(mode="overlay", sections=[FIRST]))
        asked = widths(job.look(mode="overlay", sections=[FIRST], resolution=ASKED))
        marked = widths(job.mark_damage(section=FIRST, regions=["root"], resolution=ASKED))
        picture = job.look(mode="overlay", sections=[FIRST])["pictures"][0]["id"]
        zoomed = widths(job.zoom(box=[10, 10, 120, 120], picture=picture, resolution=ASKED))
    assert asked == {ASKED}
    assert all(2 * ASKED <= width <= 2 * ASKED + ASKED // 10 for width in marked), marked
    assert zoomed == {ASKED}
    assert default and default != {ASKED}
