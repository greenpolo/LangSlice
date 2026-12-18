"""An atlas's space context is worked out once for an atlas object.

Its shape is the template's, and a BrainGlobe atlas opens its template file at
each read, so the context is kept while the atlas object lives: the template is
read once however often the context is asked for.
"""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace
from typing import Any

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.space import atlas_space_context


class CountingAtlas:
    """An atlas that counts the reads of its template."""

    atlas_name = "counting"
    orientation = "asr"
    resolution = (25.0, 25.0, 25.0)

    def __init__(self, shape: tuple[int, int, int]) -> None:
        self.volume = np.zeros(shape, dtype=np.uint8)
        self.reads = 0

    @property
    def template(self) -> np.ndarray:
        self.reads += 1
        return self.volume

    @property
    def annotation(self) -> np.ndarray:
        return self.volume


def namespace_atlas(shape: tuple[int, int, int]) -> Any:
    """An atlas that cannot be a weak key: a ``SimpleNamespace`` has no hash."""
    volume = np.zeros(shape, dtype=np.uint8)
    return SimpleNamespace(
        atlas_name="plain",
        orientation="asr",
        template=volume,
        annotation=volume,
        resolution=(25.0, 25.0, 25.0),
    )


def test_the_template_is_read_once_for_an_atlas_object() -> None:
    atlas = CountingAtlas((20, 12, 16))
    first = atlas_space_context(atlas)
    assert atlas_space_context(atlas) is first
    assert first.shape == (20, 12, 16)
    assert atlas.reads == 1


def test_the_planes_of_an_atlas_read_its_template_once() -> None:
    atlas = CountingAtlas((20, 12, 16))
    for position_mm in (0.1, 0.2, 0.3):
        AtlasPlanes.at(atlas, "coronal", position_mm, 2.0, -1.0).pixel_to_index()
    assert atlas.reads == 1


def test_each_atlas_object_has_its_own_context() -> None:
    small, large = CountingAtlas((20, 12, 16)), CountingAtlas((40, 24, 32))
    assert atlas_space_context(small).shape == (20, 12, 16)
    assert atlas_space_context(large).shape == (40, 24, 32)
    assert atlas_space_context(small).shape == (20, 12, 16)


def test_an_atlas_that_cannot_be_kept_is_asked_every_time() -> None:
    atlas = namespace_atlas((20, 12, 16))
    first = atlas_space_context(atlas)
    atlas.template = np.zeros((40, 24, 32), dtype=np.uint8)
    assert first.shape == (20, 12, 16)
    assert atlas_space_context(atlas).shape == (40, 24, 32)


def test_a_kept_context_does_not_keep_its_atlas_alive() -> None:
    atlas = CountingAtlas((20, 12, 16))
    atlas_space_context(atlas)
    gone = weakref.ref(atlas)
    del atlas
    gc.collect()
    assert gone() is None
