"""The atlas cache gives the atlas BrainGlobe gave: a second load reads its facts and volumes
back without BrainGlobe, planes sampled through it equal planes sampled without it, kept facts
are dropped once what they were read from changes, and nothing is kept with the cache off.

BrainGlobe's object is a stand-in with its attributes; the files its facts were "read from" are
the test's own."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from langslice.core.atlas.atlas import CACHE_ENV, BrainAtlas, brain_scale, load_atlas
from langslice.core.atlas.planes import AtlasPlanes

NAME = "toy_mouse_100um"
SHAPE = (9, 5, 4)
ATLAS = "langslice.core.atlas.atlas"


class BrainGlobe:
    """Makes the stand-in BrainGlobe object, counting how often it is asked to."""

    def __init__(self) -> None:
        self.times = 0
        template = (np.arange(np.prod(SHAPE), dtype=np.uint16) * 37 % 1000).reshape(SHAPE)
        records = ((997, "root", [997]), (8, "grey", [997, 8]))
        self.made = SimpleNamespace(
            atlas_name=NAME,
            orientation="asr",
            resolution=(100.0, 100.0, 100.0),
            shape=SHAPE,
            metadata={"version": "1.0", "species": "Mus musculus"},
            structures={
                key: {"id": key, "acronym": acronym, "name": acronym, "rgb_triplet": [1, 2, 3]}
                | {"structure_id_path": path, "mesh": "never read"}
                for key, acronym, path in records
            },
            additional_references={"nissl": np.full(SHAPE, 7, np.uint16)},
            template=template,
            annotation=np.where(template > 500, 8, 997).astype(np.uint32),
            hemispheres=np.ones(SHAPE, np.uint8),
        )

    def __call__(self, _name: str) -> SimpleNamespace:
        self.times += 1
        return self.made


@pytest.fixture
def made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[BrainGlobe]:
    """The cache on in a folder of the test, BrainGlobe the stand-in and its source files."""
    monkeypatch.setenv(CACHE_ENV, str(tmp_path / "atlas-cache"))
    monkeypatch.delenv("BRAINGLOBE_CONFIG_DIR", raising=False)
    versions = tmp_path / "atlases" / NAME
    (versions / "1_0").mkdir(parents=True)
    files = [tmp_path / "bg_config.conf", versions / "1_0" / "manifest.json", tmp_path / "terms"]
    for file in files:
        file.write_text("as BrainGlobe wrote it", encoding="utf-8")
    sources = (*(str(file) for file in files), str(versions))
    stand_in = BrainGlobe()
    monkeypatch.setattr(f"{ATLAS}.brainglobe_atlas", stand_in)
    monkeypatch.setattr(f"{ATLAS}.brainglobe_sources", lambda _made: sources)
    load_atlas.cache_clear()
    yield stand_in
    load_atlas.cache_clear()


def again() -> BrainAtlas:
    load_atlas.cache_clear()
    return load_atlas(NAME)


def test_an_atlas_read_through_the_cache_is_the_atlas_brainglobe_gave(
    made: BrainGlobe, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = load_atlas(NAME)
    for name in ("template", "annotation", "hemispheres"):
        assert np.array_equal(getattr(first, name), getattr(made.made, name))
    cached = AtlasPlanes.at(first, "coronal", 0.3, 4.0).sample("template", order=3)
    scale, nissl, times = brain_scale(first), first.volume("nissl"), made.times
    second = again()
    assert second.facts == first.facts
    assert (second.atlas_name, second.shape, second.resolution) == (NAME, SHAPE, (100.0,) * 3)
    assert second.structures[8]["acronym"] == "grey" and "mesh" not in second.structures[8]
    for name in ("template", "annotation", "hemispheres"):
        assert isinstance(getattr(second, name), np.memmap)
        assert np.array_equal(getattr(second, name), getattr(made.made, name))
    assert np.array_equal(second.volume("nissl"), nissl) and isinstance(nissl, np.memmap)
    assert np.array_equal(AtlasPlanes.at(second, "coronal", 0.3, 4.0).sample(order=3), cached)
    assert brain_scale(second) == scale and made.times == times
    monkeypatch.setenv(CACHE_ENV, "off")
    assert np.array_equal(AtlasPlanes.at(again(), "coronal", 0.3, 4.0).sample(order=3), cached)


def edited(sources: tuple[str, ...], _: pytest.MonkeyPatch) -> None:
    Path(sources[1]).write_text("a manifest edited since, longer", encoding="utf-8")


def touched(sources: tuple[str, ...], _: pytest.MonkeyPatch) -> None:
    held = os.stat(sources[2])
    os.utime(sources[2], ns=(held.st_atime_ns, held.st_mtime_ns + 2_000_000_000))


def versioned(sources: tuple[str, ...], _: pytest.MonkeyPatch) -> None:
    (Path(sources[3]) / "1_1").mkdir()


def moved(_: tuple[str, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAINGLOBE_CONFIG_DIR", "somewhere/else")


@pytest.mark.parametrize("change", [edited, touched, versioned, moved])
def test_kept_facts_are_dropped_once_what_they_were_read_from_changes(
    made: BrainGlobe, monkeypatch: pytest.MonkeyPatch, change: Callable[..., None]
) -> None:
    sources = load_atlas(NAME).facts.sources
    again()
    assert made.times == 1
    change(sources, monkeypatch)
    again()
    assert made.times == 2


def test_nothing_is_kept_with_the_cache_off(
    made: BrainGlobe, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CACHE_ENV, "off")
    atlas = load_atlas(NAME)
    assert atlas.cache is None and not isinstance(atlas.template, np.memmap)
    again()
    assert made.times == 2 and not (tmp_path / "atlas-cache").exists()
