"""A picture is one type wherever it is held, and it is saved one way.

A tool's reply gives its pictures as saved ``Picture`` objects.
"""

from __future__ import annotations

import threading
from typing import Any
from unittest import mock

import pytest

from tests.refusals import refused
from tests.slab_job import POSITIONS, slab_job

FIRST, SECOND, THIRD = POSITIONS


def test_a_replys_pictures_are_saved_pictures_a_sheet_takes() -> None:
    with slab_job(positions=POSITIONS) as job:
        looked = job.look(mode="overlay", sections=[FIRST, SECOND])
        assert len(looked.pictures) == 2
        assert all(
            picture.path is not None and picture.path.is_file() for picture in looked.pictures
        )
        numbers = [picture.number for picture in looked.pictures]
        assert numbers == sorted(numbers) and None not in numbers
        sheet = job.pictures.show(job.pictures.sheet(looked.pictures, labels=["a", "b"]))[0]
        assert sheet.number == looked.pictures[1].number + 1
        idle = job.status()
        assert idle.pictures == ()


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
        raster = section.raster(um_per_px=section.spacing_mm * 1000.0)
        assert raster.array.shape[:2] == (height, width)
        coarser = section.raster(um_per_px=2000.0 * section.spacing_mm)
        assert abs(max(coarser.array.shape[:2]) - max(width, height) / 2) <= 1


def test_look_refuses_an_argument_its_mode_does_not_take() -> None:
    with slab_job(positions=POSITIONS) as job, refused("takes"):
        job.look(mode="section", sections=[FIRST], atlas_layers=["borders"])


def drawn(job: Any, mode: str, cores: str, free_gib: float = 64.0) -> list[Any]:
    """Every picture of a look at all sections on *cores* with *free_gib*: caption, size, pixels."""
    from langslice.core.pictures import look as looks

    with (
        mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": cores}),
        mock.patch.object(looks, "free_memory_gib", return_value=free_gib),
    ):
        looked = job.look(mode=mode, sections=list(POSITIONS))
    return [(held.caption, held.image.size, held.image.tobytes()) for held in looked.pictures]


def test_sections_drawn_at_once_are_the_sections_drawn_one_at_a_time() -> None:
    """The same pictures in the same order on one core, on several (the sections after the
    first on the look's own threads) and short of memory (in turn again)."""
    from langslice.core.pictures import look as looks

    compose, threads = looks.compose_view, list[str]()

    def composed(*args: Any, **kwargs: Any) -> Any:
        threads.append(threading.current_thread().name)
        return compose(*args, **kwargs)

    here = [threading.current_thread().name] * len(POSITIONS)
    with slab_job(positions=POSITIONS) as job, mock.patch.object(looks, "compose_view", composed):
        in_turn = drawn(job, "overlay", "1")
        assert threads == here
        threads.clear()
        at_once = drawn(job, "overlay", "8")
        assert threads[0] == here[0] and all(name.startswith("look") for name in threads[1:])
        threads.clear()
        assert drawn(job, "overlay", "8", free_gib=0.001) == at_once == in_turn
        assert threads == here
        assert drawn(job, "section", "8") == drawn(job, "section", "1")


def test_the_first_section_that_fails_is_the_one_a_look_reports() -> None:
    """Sections drawn at once fail in any order (here the last before the second); the look's
    refusal is the first one's in the order asked, as when they are drawn in turn."""
    from langslice.core.pictures import look as looks
    from langslice.core.refusal import RefusedError

    layers, names, last_failed = looks.placement_layers, list(POSITIONS), threading.Event()

    def failing(ws: Any, state: Any, record: Any, *args: Any, **kwargs: Any) -> Any:
        if record.id == names[0]:
            return layers(ws, state, record, *args, **kwargs)
        if record.id == names[1]:
            last_failed.wait(timeout=30)
        last_failed.set()
        raise RefusedError(f"{record.id} could not be drawn")

    facts: list[object] = []
    last_failed.set()
    with (
        slab_job(positions=POSITIONS) as job,
        mock.patch.object(looks, "placement_layers", failing),
    ):
        for cores in ("1", "8"):
            with refused(f"{names[1]} could not be drawn") as refusal:
                drawn(job, "overlay", cores)
            facts.append(refusal.value.facts)
            last_failed.clear()
    assert facts[0] == facts[1]
