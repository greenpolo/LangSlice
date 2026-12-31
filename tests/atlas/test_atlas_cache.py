"""The atlas cache gives the atlas BrainGlobe gave: its facts and volumes read back the same,
planes sampled through it equal planes sampled without it, kept facts are dropped once what
they were read from changes, and nothing is kept with the cache off.

The BrainGlobe object is a stand-in with BrainGlobe's attributes; the files its facts were
"read from" are the test's own."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from langslice.core.atlas.disk_cache import ENV, built_volume, cache_root
from langslice.core.atlas.load import HeldAtlas, Source, facts_of, remember, remembered
from langslice.core.atlas.planes import AtlasPlanes

NAME = "toy_mouse_100um"
SHAPE = (9, 5, 4)
STRUCTURES = {
    997: {"id": 997, "acronym": "root", "name": "root", "structure_id_path": [997]},
    8: {"id": 8, "acronym": "grey", "name": "Grey", "structure_id_path": [997, 8]},
}


class Made:
    """Makes the stand-in BrainGlobe object, counting how often it is asked to."""

    def __init__(self) -> None:
        self.times = 0
        template = (np.arange(np.prod(SHAPE), dtype=np.uint16) * 37 % 1000).reshape(SHAPE)
        self.atlas = SimpleNamespace(
            atlas_name=NAME,
            orientation="asr",
            resolution=(100.0, 100.0, 100.0),
            shape=SHAPE,
            metadata={"version": "1.0"},
            structures={
                key: {**value, "rgb_triplet": [1, 2, 3]} for key, value in STRUCTURES.items()
            },
            additional_references={"nissl": np.full(SHAPE, 7, np.uint16)},
            template=template,
            annotation=np.where(template > 500, 8, 997).astype(np.uint32),
            hemispheres=np.ones(SHAPE, np.uint8),
        )

    def __call__(self) -> Any:
        self.times += 1
        return self.atlas


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Source:
    """The cache on in a folder of the test, and the files the stand-in's facts were read from."""
    monkeypatch.setenv(ENV, str(tmp_path / "atlas-cache"))
    monkeypatch.delenv("BRAINGLOBE_CONFIG_DIR", raising=False)
    versions = tmp_path / "atlases" / NAME
    (versions / "1_0").mkdir(parents=True)
    files = [tmp_path / "bg_config.conf", versions / "1_0" / "manifest.json", tmp_path / "terms"]
    for file in files:
        file.write_text("as BrainGlobe wrote it", encoding="utf-8")
    held = Source.now([str(file) for file in files], str(versions))
    assert held is not None
    return held


def test_an_atlas_read_through_the_cache_is_the_atlas_brainglobe_gave(
    source: Source, monkeypatch: pytest.MonkeyPatch
) -> None:
    made = Made()
    remember(facts_of(made.atlas), source)
    facts = remembered(NAME)
    assert facts == facts_of(made.atlas)
    first, later = HeldAtlas(facts, made), Made()
    second = HeldAtlas(facts, later)
    assert (second.atlas_name, second.shape, second.resolution) == (NAME, SHAPE, (100.0,) * 3)
    assert second.structures[8]["acronym"] == "grey"
    for name in ("template", "annotation", "hemispheres"):
        assert np.array_equal(getattr(first, name), getattr(made.atlas, name))
        assert isinstance(getattr(second, name), np.memmap)
        assert np.array_equal(getattr(second, name), getattr(made.atlas, name))
    assert later.times == 0
    assert np.array_equal(
        second.additional_references["nissl"], made.atlas.additional_references["nissl"]
    )
    cached = AtlasPlanes.at(second, "coronal", 0.3, 4.0).sample("template", order=3)
    monkeypatch.setenv(ENV, "off")
    fresh = AtlasPlanes.at(Made().atlas, "coronal", 0.3, 4.0).sample("template", order=3)
    assert np.array_equal(cached, fresh)


def edited(source: Source, _: pytest.MonkeyPatch) -> None:
    Path(source.files[1][0]).write_text("a manifest edited since, longer", encoding="utf-8")


def touched(source: Source, _: pytest.MonkeyPatch) -> None:
    held = os.stat(source.files[2][0])
    os.utime(source.files[2][0], ns=(held.st_atime_ns, held.st_mtime_ns + 2_000_000_000))


def versioned(source: Source, _: pytest.MonkeyPatch) -> None:
    (Path(source.folder) / "1_1").mkdir()


def moved(_: Source, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAINGLOBE_CONFIG_DIR", "somewhere/else")


@pytest.mark.parametrize("change", [edited, touched, versioned, moved])
def test_kept_facts_are_dropped_once_what_they_were_read_from_changes(
    source: Source, monkeypatch: pytest.MonkeyPatch, change: Callable[..., None]
) -> None:
    remember(facts_of(Made().atlas), source)
    assert remembered(NAME) is not None
    change(source, monkeypatch)
    assert remembered(NAME) is None


def test_nothing_is_kept_with_the_cache_off(
    source: Source, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV, "off")
    assert cache_root() is None
    remember(facts_of(Made().atlas), source)
    assert remembered(NAME) is None
    volume = built_volume(Made().atlas, "ramp", lambda allocate: allocate(SHAPE, np.float32))
    assert not isinstance(volume, np.memmap) and volume.shape == SHAPE
