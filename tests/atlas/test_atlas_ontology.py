"""The atlas hierarchy a RegionSet walks: tree cover, partitions by a set,
published partitions, and walks that keep each member's side.

The tree is a slice of Allen's (the real ids and parents), so the two
tree-cover examples are facts about the Allen mouse atlas."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from langslice.core.atlas.ontology import PARTITIONS, Ontology
from langslice.core.atlas.regions import RegionSet
from langslice.core.refusal import RefusalCode, RefusedError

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


def test_the_tree_cover_matches_the_allen_examples() -> None:
    ontology = Ontology.build(_atlas())
    assert _acronyms(ontology, ontology.cover(_ids("P", "MB", "TH", "MY", "CB", "HY"))) == {
        "BS",
        "CB",
    }
    assert _acronyms(ontology, ontology.cover(_ids("RE", "Xi", "PVT", "PT", "TH"))) == {
        "MTN",
        "TH",
    }


def test_labels_are_partitioned_by_the_nearest_member_on_their_path() -> None:
    ontology = Ontology.build(_atlas())
    labels = np.array([[ALLEN_SLICE["RE"][0], ALLEN_SLICE["P"][0]], [0, ALLEN_SLICE["CB"][0]]])
    parted = ontology.partition_of(_ids("MTN", "BS"), labels)
    assert parted.tolist() == [[ALLEN_SLICE["MTN"][0], ALLEN_SLICE["BS"][0]], [0, 0]]
    huge = np.array([614454277], dtype=np.uint32)
    assert ontology.partition_of(_ids("BS"), huge).tolist() == [0]


def test_referenced_regions_are_those_the_annotation_holds_and_their_ancestors() -> None:
    held = Ontology.build(_atlas()).referenced
    assert set(_ids("PVT", "RE", "MTN", "TH", "P", "HB", "BS", "grey", "root")) <= held
    assert not set(_ids("Xi", "PT", "CB", "Isocortex")) & held


def test_published_partitions_are_data_and_refused_where_an_atlas_has_none() -> None:
    assert (PARTITIONS / "NOTICE").is_file()
    assert {"allen_mouse_25um", "kim_mouse_25um"} <= {
        folder.name for folder in PARTITIONS.iterdir() if folder.is_dir()
    }
    divisions = Ontology.build(_atlas()).partition("major_divisions")
    assert set(divisions) <= {sid for sid, _parent in ALLEN_SLICE.values()}
    assert {ALLEN_SLICE["Isocortex"][0], ALLEN_SLICE["CB"][0]} <= set(divisions)
    with pytest.raises(RefusedError) as refused:
        Ontology.build(_atlas("whs_sd_rat_39um")).partition("summary_structures")
    assert refused.value.code == RefusalCode.NOT_FOUND
    assert "kim_mouse_25um" in str(refused.value)


def test_a_region_set_walks_keep_each_members_side_and_combine_as_sets() -> None:
    regions = RegionSet.of(_atlas(), ["MTN:left", "HB"])
    assert regions.children().names == ("PVT:left", "PT:left", "RE:left", "Xi:left", "P", "MY")
    assert regions.parents().names == ("DORpm:left", "BS")
    assert regions.at_depth(2).names == ("BS:left", "BS")
    assert regions.ancestors().acronyms[:2] == ("DORpm", "TH")
    assert regions.leaves().names[-2:] == ("P", "MY")
    assert RegionSet.of(_atlas(), ["P", "MY", "PVT:left"]).cover().names == ("HB", "PVT:left")
    assert RegionSet.of(_atlas(), ["MB"]).siblings().acronyms == ("IB", "HB")
    other = RegionSet.of(_atlas(), ["HB", "CB"])
    assert (regions | other).names == ("MTN:left", "HB", "CB")
    assert (regions & other).names == ("HB",) and (regions - other).names == ("MTN:left",)
    assert "HB" in regions and ALLEN_SLICE["HB"][0] in regions and "CB" not in regions
    assert regions.referenced().names == ("MTN:left", "HB")
    present = np.array([[ALLEN_SLICE["P"][0]]])
    assert regions.present_in(present).names == ("HB",)
    assert regions.colours[1] == (ALLEN_SLICE["HB"][0] % 256, 0, 0)
