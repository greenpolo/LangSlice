"""A box or a region of a ``look`` picture drawn again at more detail (``look(zoom=, region=)``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from langslice.core.refusal import RefusedError
from tests.slab_job import POSITIONS, slab_job

SECTION = "s0.png"
BOX = (10, 10, 120, 120)
OTHER_BOX = (150, 100, 260, 210)


def correlation(first: np.ndarray, second: np.ndarray) -> float:
    a = first.ravel() - first.mean()
    b = second.ravel() - second.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def window(reply: Any) -> list[float]:
    """The zoom window a reply's first picture saved in its ``view.json``."""
    view = Path(reply["pictures"][0]["path"]).parent / "view.json"
    return json.loads(view.read_text(encoding="utf-8"))["recipe"]["args"]["zoom"]


def test_a_zoom_draws_the_box_of_the_unzoomed_picture_again_and_saves_its_window() -> None:
    with slab_job(positions=POSITIONS) as job:
        whole = job.look(mode="overlay", sections=[SECTION])
        zoomed = job.look(mode="overlay", sections=[SECTION], zoom=list(BOX))
        picture, shown = whole.pictures[0], zoomed.pictures[0]
        assert shown.number is not None and shown.number > (picture.number or 0)
        width = shown.image.width
        source = Image.fromarray(np.asarray(picture.image.convert("L")))
        zoomed_grey = np.asarray(shown.image.convert("L").crop((0, 0, width, width)), float)
        for box, at_least, at_most in ((BOX, 0.6, 1.0), (OTHER_BOX, -1.0, 0.3)):
            crop = np.asarray(source.crop(box).resize((width, width)), float)
            assert at_least <= correlation(zoomed_grey, crop) <= at_most
        x0, y0, x1, y1 = window(zoomed)
        assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
        with pytest.raises(RefusedError, match="one section"):
            job.look(mode="overlay", zoom=list(BOX))
        with pytest.raises(RefusedError, match="no area"):
            job.look(mode="overlay", sections=[SECTION], zoom=[5000, 5000, 6000, 6000])


def test_a_zoom_on_a_region_and_at_a_resolution_is_drawn_to_size() -> None:
    with slab_job(positions=POSITIONS) as job:
        whole = job.look(mode="overlay", sections=[SECTION], region="CTX").pictures[0]
        small = job.look(mode="overlay", sections=[SECTION], region="CTX", resolution=300)
        assert whole.number is not None and small.pictures[0].number is not None
        assert small.pictures[0].image.width == 300 and whole.image.width > 300
        with pytest.raises(RefusedError, match="region zooms on one overlay"):
            job.look(mode="section", sections=[SECTION], region="CTX")


def test_a_section_and_an_atlas_position_zoom_too() -> None:
    with slab_job(positions=POSITIONS) as job:
        for reply in (
            job.look(mode="section", sections=[SECTION], zoom=list(BOX)),
            job.look(mode="atlas", positions_mm=[0.15], zoom=list(BOX)),
        ):
            x0, y0, x1, y1 = window(reply)
            assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
