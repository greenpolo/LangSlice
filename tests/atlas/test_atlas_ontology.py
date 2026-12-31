"""The atlas hierarchy: walks from a region, the regions the annotation
holds, and a region set's members found by name or id.

The tree is a slice of Allen's (the real ids and parents)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from langslice.core.atlas.ontology import Ontology
from langslice.core.atlas.regions import RegionSet

ALLEN_SLICE: dict[str, tuple[int, str | None]] = {
    "root": (997, None),
    "grey": (8, "root"),
    "CH": (567, "grey"),
    "Isocortex": (315, "CH"),
    "BS": (343, "grey"),
    "IB": (1129, "BS"),
    "TH": (549, "IB"),
    "DORsm": (864, "TH"),
    "DORpm": (856, "TH"),
    "MTN": (571, "DORpm"),
    "ATN": (239, "DORpm"),
    "PVT": (149, "MTN"),
    "PT": (15, "MTN"),
    "RE": (181, "MTN"),
    "Xi": (560, "MTN"),
    "HY": (1097, "IB"),
    "MB": (313, "BS"),
    "HB": (1065, "BS"),
    "P": (771, "HB"),
    "MY": (354, "HB"),
    "CB": (512, "grey"),
}


def _atlas(name: str = "allen_mouse_25um") -> Any:
    ids = {acronym: sid for acronym, (sid, _parent) in ALLEN_SLICE.items()}

    def route(acronym: str) -> list[int]:
        parent = ALLEN_SLICE[acronym][1]
        return [*(route(parent) if parent else []), ids[acronym]]

    records = [
        {
            "id": sid,
            "acronym": acronym,
            "name": acronym,
            "structure_id_path": route(acronym),
            "rgb_triplet": [sid % 256, 0, 0],
        }
        for acronym, (sid, _parent) in ALLEN_SLICE.items()
    ]
    annotation = np.array([[[ids["PVT"], ids["RE"], ids["P"], 0]]], dtype=np.uint32)
    return SimpleNamespace(atlas_name=name, structures=records, annotation=annotation)


def _ids(*acronyms: str) -> list[int]:
    return [ALLEN_SLICE[acronym][0] for acronym in acronyms]


def _acronyms(ontology: Ontology, ids: tuple[int, ...]) -> set[str]:
    return {ontology.acronym[sid] for sid in ids}


def test_referenced_regions_are_those_the_annotation_holds_and_their_ancestors() -> None:
    held = Ontology.build(_atlas()).referenced
    assert set(_ids("PVT", "RE", "MTN", "TH", "P", "HB", "BS", "grey", "root")) <= held
    assert not set(_ids("Xi", "PT", "CB", "Isocortex")) & held


def test_the_tree_walks_from_a_region_to_its_children_descendants_and_ancestors() -> None:
    ontology = Ontology.build(_atlas())
    mtn = ALLEN_SLICE["MTN"][0]
    assert _acronyms(ontology, ontology.children(mtn)) == {"PVT", "PT", "RE", "Xi"}
    assert _acronyms(ontology, ontology.ancestors(mtn)) == {
        "DORpm",
        "TH",
        "IB",
        "BS",
        "grey",
        "root",
    }
    assert ontology.ancestors(mtn)[0] == ALLEN_SLICE["DORpm"][0]
    assert ontology.with_descendants([mtn]).tolist() == sorted(_ids("MTN", "PVT", "PT", "RE", "Xi"))
    assert ontology.depth[mtn] == 6 and mtn in ontology and 12345 not in ontology


def test_a_region_set_finds_its_members_by_name_or_id_and_gives_their_colour() -> None:
    regions = RegionSet.of(_atlas(), ["MTN:left", "HB"])
    assert "HB" in regions and ALLEN_SLICE["HB"][0] in regions and "CB" not in regions
    assert regions.acronyms == ("MTN", "HB")
    assert regions.colours[1] == (ALLEN_SLICE["HB"][0] % 256, 0, 0)
