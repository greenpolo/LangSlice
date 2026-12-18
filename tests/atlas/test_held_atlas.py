"""The atlas as a process holds it: the facts kept of a BrainGlobe atlas in the atlas cache, when
they are read back and when they are dropped, and what a held atlas asks BrainGlobe's object for.

The BrainGlobe object here is a stand-in with BrainGlobe's attributes; the files it was "read
from" are files of the test.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from langslice.core.atlas.disk_cache import ENV
from langslice.core.atlas.held import HeldAtlas, Source, facts_of, remember, remembered
from langslice.core.atlas.images import added_images, atlas_images
from langslice.core.atlas.ontology import ontology_of

NAME = "toy_mouse_100um"
SHAPE = (4, 3, 2)
RECORDS = [
    {
        "id": 997,
        "parent_structure_id": None,
        "annotation_value": 997,
        "name": "root",
        "acronym": "root",
        "rgb_triplet": [255, 255, 255],
        "structure_id_path": [997],
        "mesh_filename": Path("meshes/997"),
        "mesh": None,
    },
    {
        "id": 8,
        "parent_structure_id": 997,
        "annotation_value": 8,
        "name": "Basic cell groups and regions",
        "acronym": "grey",
        "rgb_triplet": [191, 218, 227],
        "structure_id_path": [997, 8],
        "mesh_filename": Path("meshes/8"),
        "mesh": None,
    },
]


class Made:
    """Makes the stand-in BrainGlobe object, counting how often it is asked to."""

    def __init__(self) -> None:
        self.times = 0
        self.atlas = SimpleNamespace(
            atlas_name=NAME,
            orientation="asr",
            resolution=(100.0, 100.0, 100.0),
            shape=SHAPE,
            metadata={"version": "1.0", "resolution": [100.0, 100.0, 100.0], "shape": list(SHAPE)},
            structures={record["id"]: dict(record) for record in RECORDS},
            additional_references={"nissl": np.full(SHAPE, 7, np.uint16)},
            template=np.arange(24, dtype=np.uint16).reshape(SHAPE),
            annotation=np.full(SHAPE, 8, np.uint32),
            hemispheres=np.ones(SHAPE, np.uint8),
            hierarchy="the tree BrainGlobe builds",
        )

    def __call__(self) -> Any:
        self.times += 1
        return self.atlas


def read(atlas: Any, name: str) -> np.ndarray:
    return np.asarray(getattr(atlas, name))


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The atlas cache switched on in a folder of the test."""
    folder = tmp_path / "atlas-cache"
    monkeypatch.setenv(ENV, str(folder))
    return folder


@pytest.fixture
def read_from(tmp_path: Path) -> tuple[list[str], str]:
    """The files and the versions folder the stand-in's facts were read from."""
    versions = tmp_path / "brainglobe" / "atlases" / NAME
    (versions / "1_0").mkdir(parents=True)
    files = [
        tmp_path / "bg_config.conf",
        versions / "1_0" / "manifest.json",
        tmp_path / "terms.csv",
    ]
    for file in files:
        file.write_text("as BrainGlobe wrote it", encoding="utf-8")
    return [str(file) for file in files], str(versions)


def kept(read_from: tuple[list[str], str]) -> None:
    source = Source.now(*read_from)
    assert source is not None
    remember(facts_of(Made().atlas), source)


def test_the_facts_kept_of_an_atlas_read_back_as_brainglobe_gave_them(
    cache: Path, read_from: tuple[list[str], str]
) -> None:
    facts = facts_of(Made().atlas)
    kept(read_from)

    assert remembered(NAME) == facts
    assert facts.resolution == (100.0, 100.0, 100.0)
    assert facts.shape == SHAPE
    assert facts.additional_references == ("nissl",)
    assert [sorted(record) for record in facts.structures] == [
        sorted(key for key in record if key not in ("mesh", "mesh_filename")) for record in RECORDS
    ]
    assert (cache / "facts" / f"{NAME}.json").is_file()


def edited_manifest(files: list[str], _folder: str, _monkeypatch: pytest.MonkeyPatch) -> None:
    Path(files[1]).write_text("a manifest edited since, longer than it was", encoding="utf-8")


def edited_terminology(files: list[str], _folder: str, _monkeypatch: pytest.MonkeyPatch) -> None:
    held = os.stat(files[2])
    os.utime(files[2], ns=(held.st_atime_ns, held.st_mtime_ns + 2_000_000_000))


def new_version(_files: list[str], folder: str, _monkeypatch: pytest.MonkeyPatch) -> None:
    (Path(folder) / "1_1").mkdir()


def removed_configuration(files: list[str], _folder: str, _monkeypatch: pytest.MonkeyPatch) -> None:
    Path(files[0]).unlink()


def another_configuration_folder(
    _files: list[str], _folder: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BRAINGLOBE_CONFIG_DIR", "somewhere/else")


@pytest.mark.parametrize(
    "change",
    [
        edited_manifest,
        edited_terminology,
        new_version,
        removed_configuration,
        another_configuration_folder,
    ],
)
def test_kept_facts_are_dropped_once_what_they_were_read_from_changes(
    cache: Path,
    read_from: tuple[list[str], str],
    monkeypatch: pytest.MonkeyPatch,
    change: Any,
) -> None:
    monkeypatch.delenv("BRAINGLOBE_CONFIG_DIR", raising=False)
    kept(read_from)
    assert remembered(NAME) is not None

    change(*read_from, monkeypatch)

    assert remembered(NAME) is None


def test_no_facts_are_kept_with_the_cache_off(
    read_from: tuple[list[str], str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(ENV, "off")
    kept(read_from)
    assert remembered(NAME) is None

    monkeypatch.setenv(ENV, str(tmp_path / "atlas-cache"))
    assert remembered(NAME) is None


def test_facts_that_json_does_not_hold_are_not_kept(
    cache: Path, read_from: tuple[list[str], str]
) -> None:
    made = Made()
    made.atlas.structures[8]["rgb_triplet"] = (191, 218, 227)
    source = Source.now(*read_from)
    assert source is not None

    remember(facts_of(made.atlas), source)

    assert remembered(NAME) is None
    assert not (cache / "facts" / f"{NAME}.json").exists()


def test_a_source_with_a_file_missing_is_none(read_from: tuple[list[str], str]) -> None:
    files, folder = read_from
    assert Source.now(files, folder) is not None
    assert Source.now([*files, str(Path(folder) / "not-there")], folder) is None
    assert Source.now(files, str(Path(folder) / "not-there")) is None


def test_a_held_atlas_answers_from_its_facts_without_brainglobes_object(cache: Path) -> None:
    made = Made()
    atlas = HeldAtlas(facts_of(made.atlas), made, read)

    assert atlas.atlas_name == NAME
    assert atlas.orientation == "asr"
    assert atlas.resolution == (100.0, 100.0, 100.0)
    assert atlas.shape == SHAPE
    assert atlas.metadata["version"] == "1.0"
    assert list(atlas.structures) == [997, 8]
    assert atlas.structures[8]["acronym"] == "grey"
    assert "mesh" not in atlas.structures[8]
    assert list(atlas.additional_references) == ["nissl"]
    assert ontology_of(atlas).parent[8] == 997
    assert added_images(atlas) == {}
    assert made.times == 0


def test_a_held_atlas_reads_a_volume_from_brainglobe_once_then_from_the_cache(cache: Path) -> None:
    made = Made()
    first = HeldAtlas(facts_of(made.atlas), made, read)

    template = first.template
    assert made.times == 1
    assert np.array_equal(template, made.atlas.template)
    assert template.dtype == np.uint16

    later = Made()
    second = HeldAtlas(facts_of(later.atlas), later, read)
    assert isinstance(second.template, np.memmap)
    assert np.array_equal(second.template, made.atlas.template)
    assert atlas_images(second)[0] == "template"
    assert later.times == 0

    assert np.array_equal(second.annotation, made.atlas.annotation)
    assert later.times == 1
    assert np.array_equal(second.annotation, made.atlas.annotation)
    assert later.times == 1


def test_brainglobes_object_is_let_go_once_a_volume_read_from_it_is_in_the_cache(
    cache: Path,
) -> None:
    made = Made()
    atlas = HeldAtlas(facts_of(made.atlas), made, read, made=made.atlas)

    assert atlas.brainglobe is made.atlas
    assert made.times == 0
    assert isinstance(atlas.annotation, np.memmap)
    assert made.times == 0
    assert isinstance(atlas.hemispheres, np.memmap)
    assert made.times == 1
    assert atlas.brainglobe is made.atlas
    assert made.times == 2


def test_brainglobes_object_is_kept_while_its_volumes_are_not_in_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV, "off")
    made = Made()
    atlas = HeldAtlas(facts_of(made.atlas), made, read)

    assert np.array_equal(atlas.annotation, made.atlas.annotation)
    assert np.array_equal(atlas.hemispheres, made.atlas.hemispheres)
    assert not isinstance(atlas.annotation, np.memmap)
    assert made.times == 1


def test_what_a_held_atlas_does_not_hold_is_read_from_brainglobes_object(cache: Path) -> None:
    made = Made()
    atlas = HeldAtlas(facts_of(made.atlas), made, read)

    assert atlas.hierarchy == "the tree BrainGlobe builds"
    assert atlas.brainglobe is made.atlas
    assert np.array_equal(atlas.additional_references["nissl"], np.full(SHAPE, 7, np.uint16))
    assert "golgi" not in atlas.additional_references
    assert getattr(atlas, "no_such_attribute_of_brainglobe", None) is None
    assert made.times == 1
