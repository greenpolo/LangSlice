"""The region tree and region sets: the tree holds the regions the annotation references and
reads labels at a depth; an entry carries its descendants and side and an unknown name is refused
with the closest; ``left`` and ``right`` are the animal's hemispheres on any plane and under any
placement; a picture's halves follow the placement."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.atlas.planes import ANNOTATION, AtlasPlanes
from langslice.core.atlas.regions import (
    SHOWN_LEFT_RIGHT,
    SHOWN_TOP_BOTTOM,
    PlaneSides,
    RegionSet,
    plane_sides,
    restrict,
    sides_for,
)
from langslice.core.refusal import RefusedError
from tests.allen_slab import CTX, ROOT, STR, VL, VS, AllenSlab, ids_of

ATLAS = AllenSlab()
TREE = ATLAS.ontology
UNKNOWN_ID = 12345
TILTED = AtlasPlanes.at(ATLAS, "coronal", 0.12, 4.0, 12.0)
MIRROR = np.array([[-2.0, 0.0, 400.0], [0.0, 2.0, 8.0], [0.0, 0.0, 1.0]])
UPRIGHT = np.array([[2.0, 0.0, 10.0], [0.0, 2.0, 8.0], [0.0, 0.0, 1.0]])
QUARTER = np.array([[0.0, -2.0, 300.0], [2.0, 0.0, 8.0], [0.0, 0.0, 1.0]])


def test_the_tree_holds_the_referenced_regions_and_reads_labels_at_a_depth() -> None:
    voxels = {int(sid) for sid in np.unique(ATLAS.annotation)} - {0}
    assert TREE.referenced == voxels | {up for sid in voxels for up in TREE.ancestors(sid)}
    assert set(TREE.parent) - TREE.referenced
    assert TREE.with_descendants([VS]).tolist() == sorted({VS, *TREE.descendants(VS)})
    labels = np.array([[VL, CTX, 0, UNKNOWN_ID]], dtype=np.uint32)
    held = TREE.at_depth(labels, TREE.depth[VS])
    assert held.dtype == labels.dtype and held.shape == labels.shape
    assert held[0, 0] == VS and held[0, 2:].tolist() == [0, UNKNOWN_ID]
    assert TREE.at_depth(labels, 0)[0, :2].tolist() == [ROOT, ROOT]
    assert TREE.find(str(STR))[0] == STR


def test_an_entry_carries_its_descendants_and_its_side() -> None:
    regions = RegionSet.of(ATLAS, ["VS", "ctx:Right", str(STR)])
    assert regions.names == ("VS", "ctx:Right", str(STR))
    assert regions.sides == (None, "right", None)
    cortex, striatum, ventricles = (set(ids_of(name).tolist()) for name in ("CTX", "STR", "VS"))
    assert regions.entries[1].ids.tolist() == sorted(cortex) and regions.entries[1].root == CTX
    assert regions.ids.dtype == np.int64
    assert regions.ids.tolist() == sorted(ventricles | cortex | striatum)
    assert [region.root for region in regions] == [VS, CTX, STR] and len(regions) == 3
    empty = RegionSet.of(ATLAS, [])
    assert len(empty) == 0 and empty.ids.size == 0 and empty.ids.dtype == np.int64
    assert empty.masks(np.array([0, CTX])).shape == (0, 2)
    with pytest.raises(RefusedError, match="Unknown atlas structures") as missing:
        RegionSet.of(ATLAS, ["CTX", "CTZ", f"{UNKNOWN_ID}:left"])
    assert "Unknown atlas structures: CTZ, 12345" in str(missing.value)
    assert missing.value.facts["unknown"] == ["CTZ", str(UNKNOWN_ID)]
    assert any("CTX" in item for item in missing.value.facts["suggestions"]["CTZ"])
    with pytest.raises(RefusedError, match="Unknown side"):
        RegionSet.of(ATLAS, ["CTX:port"])


def test_left_and_right_are_the_animals_hemispheres_on_a_tilted_plane() -> None:
    regions = RegionSet.of(ATLAS, ["CTX:left", "CTX:right", "CTX"])
    labels = TILTED.sample(ANNOTATION)
    sides = regions.sides_on(TILTED)
    assert sides is not None and sides.halves is None
    left, right, both = regions.masks(labels, sides)
    assert left.any() and right.any()
    assert not (left & right).any() and np.array_equal(left | right, both)
    assert np.array_equal(left, both & TILTED.left_hemisphere())
    assert np.array_equal(regions.mask(labels, sides), both)
    hemispheres = PlaneSides(TILTED.left_hemisphere())
    assert np.array_equal(regions.masks(labels, hemispheres), np.stack([left, right, both]))
    for placement in (UPRIGHT, MIRROR, QUARTER):
        placed = sides_for(regions.names, TILTED, placement)
        assert placed is not None
        assert np.array_equal(regions.masks(labels, placed)[0], left)
    assert np.array_equal(TILTED.mask(regions), both)
    assert np.array_equal(TILTED.mask(["CTX:left"]), left)


def test_a_pictures_halves_follow_the_placement() -> None:
    brain = TILTED.sample(ANNOTATION) > 0
    upright, mirrored, turned = (
        plane_sides(TILTED, placement, shown=True) for placement in (UPRIGHT, MIRROR, QUARTER)
    )
    names = [
        None if held.halves is None else held.halves.names for held in (upright, mirrored, turned)
    ]
    assert names == [SHOWN_LEFT_RIGHT, SHOWN_LEFT_RIGHT, SHOWN_TOP_BOTTOM]
    shown_left = restrict(brain, "shown_left", upright)
    assert np.array_equal(restrict(brain, "shown_right", mirrored), shown_left)
    shown_right = restrict(brain, "shown_right", upright)
    across = np.nonzero(shown_left.any(axis=0))[0], np.nonzero(shown_right.any(axis=0))[0]
    assert across[0].mean() < across[1].mean() and not (shown_left & shown_right).any()
    assert np.array_equal(restrict(brain, None, None), brain)
    with pytest.raises(RefusedError, match="shown_top"):
        restrict(brain, "shown_left", turned)
    with pytest.raises(ValueError, match="placement"):
        restrict(brain, "shown_left", plane_sides(TILTED))
    with pytest.raises(RefusedError, match="sagittal"):
        sides_for(["CTX:left"], AtlasPlanes.at(ATLAS, "sagittal", 3.0))
    assert sides_for(["CTX"], TILTED) is None
