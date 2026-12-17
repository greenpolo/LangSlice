"""The atlas a script reads in full: its region tree, acronyms for any label
image, coarser volumes, and BrainGlobe's own object."""

from __future__ import annotations

import numpy as np

from langslice.core.refusal import RefusalCode
from tests.allen_slab import ROOT, STR, TH, VL, VS
from tests.refusals import refused
from tests.slab_job import POSITIONS, slab_job


def test_the_atlas_gives_its_tree_acronyms_and_coarser_volumes() -> None:
    with slab_job(positions=POSITIONS) as job:
        atlas = job.atlas
        tree = atlas.tree
        ctx = next(sid for sid, name in tree.acronym.items() if name == "CTX")
        assert tree.parent[ctx] in tree.acronym and ctx in tree.children(tree.parent[ctx])
        labels = np.asarray(atlas.volume("annotation"))[0]
        named = atlas.acronyms(labels)
        assert named.shape == labels.shape and "CP" in set(named.ravel().tolist())
        whole = atlas.volume("template")
        coarse = atlas.volume("template", um=100.0)
        assert all(c <= w for c, w in zip(coarse.shape, whole.shape, strict=True))
        assert coarse.shape[1] == whole.shape[1] // 2
        assert abs(float(coarse.mean()) - float(whole.mean())) < 0.05 * float(whole.mean())
        assert atlas.brainglobe is not None
        assert tree.name[STR] == "Striatum" and tree.acronym[STR] == "STR"
        assert tree.parent[VL] == VS and tree.ancestors(VL) == (VS, ROOT)
        assert set(tree.descendants(VS)) >= {VL}
        assert atlas.find("Striatum").entries[0].root == STR
        assert atlas.find("lateral ventricle").roots == frozenset({VL})
        assert atlas.acronyms(np.array([[0, STR], [TH, 999]])).tolist() == [["", "STR"], ["TH", ""]]
        assert str(atlas.acronyms(STR)) == "STR" and atlas.acronyms(np.int64(TH)).shape == ()
        with refused(RefusalCode.BAD_ARGUMENT):
            atlas.volume("annotation", um=100.0)
