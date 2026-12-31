"""A picture is one type wherever it is held, and it is saved one way.

A tool's reply gives its pictures as saved ``Picture`` objects.
"""

from __future__ import annotations

import threading
from typing import Any
from unittest import mock

import pytest

from langslice.core.refusal import RefusalCode
from tests.refusals import refused
from tests.slab_job import POSITIONS, slab_job

FIRST, SECOND, THIRD = POSITIONS


def test_a_replys_pictures_are_saved_pictures_a_sheet_takes() -> None:
    with slab_job(positions=POSITIONS) as job:
        looked = job.look(mode="overlay", sections=[FIRST, SECOND], sheet=False)
        assert len(looked.pictures) == 2
        assert all(
            picture.path is not None and picture.path.is_file() for picture in looked.pictures
        )
        assert [picture.number for picture in looked.pictures] == [
            entry["id"] for entry in looked["pictures"]
        ]
        sheet = job.pictures.show(job.pictures.sheet(looked.pictures, labels=["a", "b"]))[0]
        assert sheet.number == looked.pictures[1].number + 1
        assert job.zoom(picture=sheet.number, box=[10, 30, 100, 120])["status"] == "ok"
        idle = job.status()
        assert idle.pictures == [] and "pictures" not in idle


def test_a_mirrored_transform_keeps_its_size_in_the_planes_picture() -> None:
    from types import SimpleNamespace

    from langslice.core.pictures.look import section_size

    def held(scale_x: float, scale_y: float) -> Any:
        parameters = SimpleNamespace(scale_x=scale_x, scale_y=scale_y)
        return SimpleNamespace(transform=SimpleNamespace(physical=parameters))

    assert section_size(held(1.2, 1.2)) == pytest.approx(1.2)
    assert section_size(held(1.2, -1.2)) == pytest.approx(1.2)
    assert section_size(held(-0.8, 0.8)) == pytest.approx(0.8)
    assert section_size(SimpleNamespace(transform=None)) == 1.0


def test_raster_without_pixel_size_uses_the_fit_scale() -> None:
    with slab_job(positions=POSITIONS, pixel_size_um=None) as job:
        section = job.section("s0.png")
        width, height = section.fixed_size
        raster = section.raster(um_per_px=section.spacing_um)
        assert raster.array.shape[:2] == (height, width)
        coarser = section.raster(um_per_px=2 * section.spacing_um)
        assert abs(max(coarser.array.shape[:2]) - max(width, height) / 2) <= 1


def test_look_names_atlas_layers_when_borders_is_asked_as_a_layer() -> None:
    """Pairs round 2: asking ``layers=["borders"]`` is refused, naming ``atlas_layers``."""
    with slab_job(positions=POSITIONS) as job, refused(RefusalCode.NOT_FOUND, "atlas_layers"):
        job.look(mode="section", sections=[FIRST], layers=["borders"])


def drawn(looked: Any) -> list[tuple[str, tuple[int, int], bytes]]:
    """Every picture of *looked* in its order: its caption, size and pixels."""
    return [
        (picture.caption, picture.image.size, picture.image.tobytes())
        for picture in looked.pictures
    ]


def test_sections_drawn_at_once_are_the_sections_drawn_one_at_a_time() -> None:
    """The same pictures in the same order whether a look has one core to draw its sections on
    or several, which draw the sections after the first on threads of the look's own."""
    from langslice.core.pictures import look as looks

    compose = looks.compose_canvas
    threads: list[str] = []

    def composed(*args: Any, **kwargs: Any) -> Any:
        threads.append(threading.current_thread().name)
        return compose(*args, **kwargs)

    names = list(POSITIONS)
    with slab_job(positions=POSITIONS) as job, mock.patch.object(looks, "compose_canvas", composed):
        with mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "1"}):
            in_turn = drawn(job.look(mode="overlay", sections=names))
            assert threads == [threading.current_thread().name] * len(names)
            sections_in_turn = drawn(job.look(mode="section", sections=names))
        threads.clear()
        with (
            mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "8"}),
            mock.patch.object(looks, "free_memory_gib", return_value=64.0),
        ):
            at_once = drawn(job.look(mode="overlay", sections=names))
            assert threads[0] == threading.current_thread().name and len(threads) == len(names)
            assert all(name.startswith("look") for name in threads[1:])
            sections_at_once = drawn(job.look(mode="section", sections=names))
            threads.clear()
            with mock.patch.object(looks, "free_memory_gib", return_value=0.001):
                short_of_memory = drawn(job.look(mode="overlay", sections=names))
            assert threads == [threading.current_thread().name] * len(names)
    assert len(in_turn) == len(names)
    assert at_once == in_turn == short_of_memory
    assert sections_at_once == sections_in_turn


def test_the_first_section_that_fails_is_the_one_a_look_reports() -> None:
    """Sections drawn at once fail in any order (here the last before the second); the look's
    refusal is the first one's in the order asked, as when they are drawn in turn."""
    from langslice.core.pictures import look as looks
    from langslice.core.refusal import RefusedError

    layers = looks.placement_layers
    names = list(POSITIONS)
    last_has_failed = threading.Event()

    def failing(ws: Any, state: Any, record: Any, *args: Any, **kwargs: Any) -> Any:
        if record.id == names[0]:
            return layers(ws, state, record, *args, **kwargs)
        if record.id == names[1]:
            last_has_failed.wait(timeout=30)
        else:
            last_has_failed.set()
        raise RefusedError(RefusalCode.IO_ERROR, f"{record.id} could not be drawn")

    with (
        slab_job(positions=POSITIONS) as job,
        mock.patch.object(looks, "placement_layers", failing),
    ):
        last_has_failed.set()
        with (
            mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "1"}),
            refused(RefusalCode.IO_ERROR, f"{names[1]} could not be drawn") as in_turn,
        ):
            job.look(mode="overlay", sections=names)
        last_has_failed.clear()
        with (
            mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": "8"}),
            mock.patch.object(looks, "free_memory_gib", return_value=64.0),
            refused(RefusalCode.IO_ERROR) as at_once,
        ):
            job.look(mode="overlay", sections=names)
    assert at_once.value.facts == in_turn.value.facts
