"""A call's pictures are written at once, and the files are the ones written one at a time."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from langslice.job import views
from tests.slab_job import POSITIONS, slab_job

NAMES = list(POSITIONS)
IN_FLIGHT_TIMEOUT_S = 60.0
TEXT = (".json", ".jsonl")
A_TIME = re.compile(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[.\d]*\+00:00")


def saved_files(job: Any) -> dict[str, bytes]:
    """The picture index and every file of every saved picture, by its path in the job folder,
    with the times a recipe says the job's images were made at left out: they are the one
    thing two jobs made alike differ in."""
    folder = Path(job.folder)
    files = [folder / "views.jsonl", *folder.rglob("views/**/*")]
    return {
        path.relative_to(folder).as_posix(): (
            A_TIME.sub(b"", path.read_bytes()) if path.suffix in TEXT else path.read_bytes()
        )
        for path in sorted(files)
        if path.is_file()
    }


def looked(cores: int, layers: Any) -> dict[str, bytes]:
    """The files a fresh job holds after one overlay look of its three sections on *cores*
    cores, each picture's layers made by *layers*."""
    with (
        slab_job(positions=POSITIONS) as job,
        mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": str(cores)}),
        mock.patch.object(views, "picture_layers", layers),
    ):
        reply = job.look(mode="overlay", sections=NAMES)
        assert reply["status"] == "ok", reply
        return saved_files(job)


def test_pictures_written_at_once_are_the_pictures_written_one_at_a_time() -> None:
    """Byte for byte the same files and the same index, whether the call's three pictures are
    written in turn or all three are being written at the same moment."""
    make_layers = views.picture_layers
    all_in_flight = threading.Barrier(len(NAMES), timeout=IN_FLIGHT_TIMEOUT_S)

    def together(*args: Any) -> Any:
        all_in_flight.wait()
        return make_layers(*args)

    in_turn = looked(1, make_layers)
    at_once = looked(8, together)
    assert not all_in_flight.broken
    assert len([name for name in in_turn if name.endswith("labels.tif")]) == len(NAMES)
    assert at_once == in_turn


def test_pictures_are_written_in_turn_when_no_thread_takes_work() -> None:
    """An exiting interpreter starts no thread's work: the pictures are still written."""

    class NoWork:
        """A pool as ``concurrent.futures`` leaves one once the interpreter exits."""

        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def __enter__(self) -> NoWork:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def map(self, *_args: Any) -> Any:
            raise RuntimeError("cannot schedule new futures after interpreter shutdown")

    in_turn = looked(1, views.picture_layers)
    with mock.patch.object(views, "ThreadPoolExecutor", NoWork):
        without_threads = looked(8, views.picture_layers)
    assert without_threads == in_turn


def test_a_picture_that_cannot_be_saved_leaves_the_others_in_their_order(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The second picture fails after the third is written: the index holds the first and the
    third in that order, as when they are written in turn, and the failure is logged."""
    make_layers = views.picture_layers
    third_is_made = threading.Event()

    def failing(atlas: Any, picture: Any) -> Any:
        if picture.sections == (NAMES[1],):
            third_is_made.wait(timeout=IN_FLIGHT_TIMEOUT_S)
            raise OSError("no room for this one")
        made = make_layers(atlas, picture)
        if picture.sections == (NAMES[2],):
            third_is_made.set()
        return made

    third_is_made.set()
    in_turn = looked(1, failing)
    third_is_made.clear()
    with caplog.at_level(logging.WARNING, logger=views.__name__):
        at_once = looked(8, failing)
    assert "Could not save picture" in caplog.text
    index = in_turn["views.jsonl"].decode("utf-8").splitlines()
    assert [NAMES[0] in index[0], NAMES[2] in index[1], len(index)] == [True, True, 2]
    assert at_once == in_turn
