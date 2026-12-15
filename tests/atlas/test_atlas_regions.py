"""Atlas regions by name: their ids, their hemispheres, and old stored sides.

:class:`~langslice.core.atlas.regions.RegionSet` resolves region entries once.
These tests hold that an entry carries its descendants, that ``left`` and
``right`` are the animal's hemispheres on any plane and under any placement,
that the halves of a picture follow the placement, and that a side stored
before the hemispheres took the plain names keeps its meaning.
"""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.regions import (
    SHOWN_LEFT_RIGHT,
    SHOWN_TOP_BOTTOM,
    SIDES,
    RegionSet,
    plane_sides,
    restrict,
    sides_for,
    split_side,
    structure_acronyms,
    ventricle_ids,
)
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.folder.layout import entries_2_to_3, settings_2_to_3
from langslice.job.state_file import STATE_FORMAT_VERSION, checkpoint_of, state_8_to_9
from tests.allen_slab import CTX, STR, VL, VS, AllenSlab, ids_of

ATLAS = AllenSlab()
TILTED = AtlasPlanes.at(ATLAS, "coronal", 0.12, 4.0, 12.0)
MIRROR = np.array([[-2.0, 0.0, 400.0], [0.0, 2.0, 8.0], [0.0, 0.0, 1.0]])
UPRIGHT = np.array([[2.0, 0.0, 10.0], [0.0, 2.0, 8.0], [0.0, 0.0, 1.0]])
QUARTER = np.array([[0.0, -2.0, 300.0], [2.0, 0.0, 8.0], [0.0, 0.0, 1.0]])


def test_an_entry_carries_its_descendants_and_its_side() -> None:
    regions = RegionSet.of(ATLAS, ["VS", "ctx:Right", str(STR)])
    assert regions.names == ("VS", "ctx:Right", str(STR))
    assert regions.sides == (None, "right", None)
    assert isinstance(regions.entries[0].ids, np.ndarray)
    assert regions.entries[0].ids.dtype == np.int64 and regions.entries[0].ids.ndim == 1
    assert regions.entries[0].ids.tolist() == sorted(ventricle_ids(ATLAS))
    cortex, striatum, ventricles = (set(ids_of(name).tolist()) for name in ("CTX", "STR", "VS"))
    assert regions.entries[1].ids.tolist() == sorted(cortex) and regions.entries[1].root == CTX
    assert isinstance(regions.ids, np.ndarray) and regions.ids.dtype == np.int64
    assert regions.ids.tolist() == sorted(ventricles | cortex | striatum)
    assert regions.whole_ids == frozenset(ventricles | striatum)
    assert regions.roots == frozenset({VS, CTX, STR})
    assert len(regions) == 3 and "ctx:Right" in repr(regions)
    assert list(regions) == list(regions.entries)
    assert regions[0] == regions.entries[0] and regions[0] != regions[1]
    assert regions["VS"] == regions[0] and regions["ctx:right"] == regions[1]
    assert regions["ctx"] == regions[1]
    with pytest.raises(KeyError):
        _ = regions["missing"]
    single = RegionSet.of(ATLAS, "CTX")
    assert len(single) == 1 and single.ids.tolist() == sorted(cortex)
    empty = RegionSet.of(ATLAS, [])
    assert len(empty) == 0 and empty.ids.size == 0 and empty.ids.dtype == np.int64
    assert empty.membership(np.array([0, CTX])).shape == (2, 0)
    assert structure_acronyms(ATLAS, [VL, 999]) == {VL: "VL", 999: "999"}
    member = regions.membership(np.array([0, CTX, STR, VL]))
    assert member.tolist() == [
        [False] * 3,
        [False, True, False],
        [False, False, True],
        [True, False, False],
    ]
    with pytest.raises(RefusedError) as missing:
        RegionSet.of(ATLAS, ["CTX", "CTZ", "12345:left"])
    assert missing.value.code == RefusalCode.NOT_FOUND
    assert "Unknown atlas structures: CTZ, 12345" in str(missing.value)
    assert "Closest structures:" in str(missing.value) and "CTX" in str(missing.value)
    assert missing.value.facts["unknown"] == ["CTZ", "12345"]
    assert any("CTX" in item for item in missing.value.facts["suggestions"]["CTZ"])
    with pytest.raises(ValueError, match="Unknown side"):
        RegionSet.of(ATLAS, ["CTX:port"])
    assert split_side(" CTX : Shown_Left ") == ("CTX", "shown_left")
    assert set(SIDES) == {"left", "right", *SHOWN_LEFT_RIGHT, *SHOWN_TOP_BOTTOM}


def test_left_and_right_are_the_animals_hemispheres_on_a_tilted_plane() -> None:
    regions = RegionSet.of(ATLAS, ["CTX:left", "CTX:right", "CTX"])
    labels = TILTED.sample(ANNOTATION)
    sides = regions.sides_on(TILTED)
    assert sides is not None and sides.shown_names is None
    left, right, both = regions.masks(labels, sides)
    assert left.any() and right.any()
    assert not (left & right).any() and np.array_equal(left | right, both)
    assert np.array_equal(left, both & TILTED.left_hemisphere())
    assert np.array_equal(regions.mask(labels, sides), both)
    assert np.array_equal(
        regions.masks(labels, left_hemisphere=TILTED.left_hemisphere()),
        np.stack([left, right, both]),
    )
    assert np.array_equal(
        RegionSet.of(ATLAS, ["CTX:left"]).mask(labels, left_hemisphere=TILTED.left_hemisphere()),
        left,
    )
    for placement in (UPRIGHT, MIRROR, QUARTER):
        placed = sides_for(regions.names, TILTED, placement)
        assert placed is not None
        assert np.array_equal(regions.masks(labels, placed)[0], left)
    covered = TILTED.sample(regions, order=0)
    assert np.array_equal(covered[0] > 0, left) and np.array_equal(covered[2] > 0, both)
    areas = TILTED.areas_mm2(regions)
    assert np.isclose(areas[0] + areas[1], areas[2]) and areas[0] > 0
    merged = RegionSet.of(ATLAS, ["CTX:left", "STR:left"]).merged("forebrain")
    assert merged.names == ("forebrain:left",)
    forebrain = sorted({*ids_of("CTX").tolist(), *ids_of("STR").tolist()})
    assert merged.entries[0].ids.tolist() == forebrain
    assert merged.ids.tolist() == forebrain
    with pytest.raises(ValueError, match="same side"):
        regions.merged()


def test_a_pictures_halves_follow_the_placement() -> None:
    labels = TILTED.sample(ANNOTATION)
    brain = labels > 0
    upright = plane_sides(TILTED, UPRIGHT, shown=True)
    mirrored = plane_sides(TILTED, MIRROR, shown=True)
    turned = plane_sides(TILTED, QUARTER, shown=True)
    assert upright.shown_names == mirrored.shown_names == SHOWN_LEFT_RIGHT
    assert turned.shown_names == SHOWN_TOP_BOTTOM
    shown_left = restrict(brain, "shown_left", upright)
    assert np.array_equal(restrict(brain, "shown_right", mirrored), shown_left)
    shown_right = restrict(brain, "shown_right", upright)
    across = np.nonzero(shown_left.any(axis=0))[0], np.nonzero(shown_right.any(axis=0))[0]
    assert across[0].mean() < across[1].mean() and not (shown_left & shown_right).any()
    assert np.array_equal(restrict(brain, None, None), brain)
    with pytest.raises(RefusedError) as unturned:
        restrict(brain, "shown_left", turned)
    assert unturned.value.code == RefusalCode.PRECONDITION and "shown_top" in str(unturned.value)
    with pytest.raises(ValueError, match="placement"):
        restrict(brain, "shown_left", plane_sides(TILTED))
    with pytest.raises(ValueError, match="picture"):
        TILTED.sample(RegionSet.of(ATLAS, ["CTX:shown_left"]))
    with pytest.raises(RefusedError, match="sagittal") as on_sagittal:
        sides_for(["CTX:left"], AtlasPlanes.at(ATLAS, "sagittal", 3.0))
    assert on_sagittal.value.code == RefusalCode.PRECONDITION
    assert sides_for(["CTX"], TILTED) is None


def test_a_side_stored_as_a_picture_half_keeps_its_meaning() -> None:
    assert entries_2_to_3(["CTX:left", "HY", "TH:Bottom", "12:right", "VS:top"]) == [
        "CTX:shown_left",
        "HY",
        "TH:shown_bottom",
        "12:shown_right",
        "VS:shown_top",
    ]
    spec = {"atlas": "a", "inputs": {"damaged_regions": {"s1.png": ["root:right"]}}}
    assert settings_2_to_3(spec)["inputs"]["damaged_regions"] == {"s1.png": ["root:shown_right"]}
    assert settings_2_to_3({"atlas": "a"}) == {"atlas": "a"}
    older = {
        "plane": "coronal",
        "slices": [{"id": "s1.png", "damaged_regions": ["CTX:left"]}, {"id": "s2.png"}],
        "spec": spec,
    }
    fields = state_8_to_9(older)
    assert fields["slices"][0]["damaged_regions"] == ["CTX:shown_left"]
    assert fields["slices"][1] == {"id": "s2.png"}
    assert older["slices"][0]["damaged_regions"] == ["CTX:left"]
    read = checkpoint_of({"format_version": 8, **older})
    assert read.migrations == ("state_8_to_9", "state_9_to_10")
    assert read.fields["spec"]["inputs"]["damaged_regions"]["s1.png"] == ["root:shown_right"]
    current = checkpoint_of({"format_version": STATE_FORMAT_VERSION, **older})
    assert current.fields["slices"][0]["damaged_regions"] == ["CTX:left"]
