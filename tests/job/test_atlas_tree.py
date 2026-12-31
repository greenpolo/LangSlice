"""The atlas a script reads in full: its region tree and acronyms for any label image."""

from __future__ import annotations

import numpy as np

from tests.allen_slab import ROOT, STR, TH, VL, VS
from tests.refusals import refused
from tests.slab_job import POSITIONS, slab_job


def test_the_atlas_gives_its_tree_and_acronyms() -> None:
    with slab_job(positions=POSITIONS) as job:
        atlas = job.atlas
        tree = atlas.tree
        ctx = next(sid for sid, name in tree.acronym.items() if name == "CTX")
        assert tree.parent[ctx] in tree.acronym and ctx in tree.children(tree.parent[ctx])
        labels = np.asarray(atlas.volume("annotation"))[0]
        named = atlas.acronyms(labels)
        assert named.shape == labels.shape and "CP" in set(named.ravel().tolist())
        assert tree.name[STR] == "Striatum" and tree.acronym[STR] == "STR"
        assert tree.parent[VL] == VS and tree.ancestors(VL) == (VS, ROOT)
        assert set(tree.descendants(VS)) >= {VL}
        assert atlas.find("Striatum").entries[0].root == STR
        assert [region.root for region in atlas.find("lateral ventricle")] == [VL]
        assert atlas.acronyms(np.array([[0, STR], [TH, 999]])).tolist() == [["", "STR"], ["TH", ""]]
        assert str(atlas.acronyms(STR)) == "STR" and atlas.acronyms(np.int64(TH)).shape == ()
        assert atlas.volume("template").shape == atlas.shape
        with refused():
            atlas.volume("golgi")
