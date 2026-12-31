"""A workspace keeps the working copies and channel planes it read last within a share of the
machine's memory: the ones read longest ago are dropped, the one read last is always kept, and
a section dropped is read again as it was.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest import mock

import numpy as np

from langslice.core import workspace as workspace_module
from langslice.core.workspace import KEPT_IMAGES, channel_planes_bytes, working_copy_bytes
from langslice.verbs.handle import opened_behind
from tests.slab_job import POSITIONS, slab_job

NAMES = list(POSITIONS)


@contextmanager
def room_for(copies: float, of: int) -> Iterator[list[float]]:
    """The memory share holds *copies* entries of *of* bytes each; yields the shares asked."""
    asked: list[float] = []

    def share(given: float) -> int:
        asked.append(given)
        return int(copies * of)

    with mock.patch.object(workspace_module, "memory_share_bytes", share):
        yield asked


def emptied(job: Any) -> Any:
    """The job's workspace with no working copy or channel planes kept."""
    workspace = opened_behind(job).job.workspace
    workspace.source_cache.clear()
    workspace.channel_cache.clear()
    return workspace


def test_the_working_copies_read_last_are_kept_and_the_oldest_dropped() -> None:
    with slab_job(positions=POSITIONS) as job:
        workspace = emptied(job)
        first = workspace.working_source(NAMES[0])
        one = working_copy_bytes(first)
        assert one == first[0].width * first[0].height * 4
        with room_for(2.5, one) as asked:
            for name in NAMES:
                workspace.working_source(name)
            assert list(workspace.source_cache) == NAMES[1:]
            workspace.working_source(NAMES[1])
            workspace.working_source(NAMES[0])
            assert list(workspace.source_cache) == [NAMES[1], NAMES[0]]
        assert set(asked) == {KEPT_IMAGES.memory_share}
        again = workspace.working_source(NAMES[2])
        assert again[1] == first[1]
        assert list(workspace.source_cache) == [NAMES[1], NAMES[0], NAMES[2]]


def test_a_working_copy_read_again_is_the_one_read_before() -> None:
    with slab_job(positions=POSITIONS) as job:
        workspace = emptied(job)
        kept = {name: workspace.working_source(name) for name in NAMES}
        workspace.source_cache.clear()
        with room_for(0.0, 1):
            for name in NAMES:
                image, factor = workspace.working_source(name)
                assert list(workspace.source_cache) == [name]
                assert image.tobytes() == kept[name][0].tobytes() and factor == kept[name][1]


def test_the_channel_planes_read_last_are_kept_and_the_oldest_dropped() -> None:
    with slab_job(positions=POSITIONS) as job:
        workspace = emptied(job)
        first = workspace.section_channels(NAMES[0])
        one = channel_planes_bytes(first)
        assert one == sum(plane.nbytes for plane in first[1])
        with room_for(1.5, one):
            for name in NAMES:
                names, planes = workspace.section_channels(name)
                assert names == first[0] and len(planes) == len(first[1])
            assert list(workspace.channel_cache) == NAMES[-1:]
            assert workspace.channel_names(NAMES[0]) == first[0]
        names, planes = workspace.section_channels(NAMES[0])
        assert all(np.array_equal(a, b) for a, b in zip(planes, first[1], strict=True))


def test_pictures_are_the_same_whether_the_images_are_kept_or_dropped() -> None:
    def drawn(job: Any) -> list[bytes]:
        looked = [
            *job.look(mode="overlay", sections=NAMES).pictures,
            *job.look(mode="overlay", sections=NAMES[-1:], zoom=[100, 100, 400, 400]).pictures,
            *job.look(mode="section", sections=NAMES).pictures,
        ]
        return [np.asarray(picture.image).tobytes() for picture in looked]

    with slab_job(positions=POSITIONS) as job:
        kept = drawn(job)
    with room_for(0.0, 1), slab_job(positions=POSITIONS) as job:
        dropped = drawn(job)
        assert len(opened_behind(job).job.workspace.source_cache) <= 1
        assert len(opened_behind(job).job.workspace.channel_cache) <= 1
    assert len(kept) > len(NAMES)
    assert kept == dropped
