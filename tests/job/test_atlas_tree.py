"""The atlas a script reads in full: its region tree, acronyms for any label
image, coarser volumes, and BrainGlobe's own object."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from langslice.core.atlas.held import HeldAtlas, facts_of
from langslice.core.atlas.images import atlas_images
from langslice.core.refusal import RefusalCode
from tests.allen_slab import ROOT, STR, TH, VL, VS, AllenSlab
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


def test_a_script_reads_brainglobes_own_object_made_once_with_the_added_images() -> None:
    slab = AllenSlab()
    own = SimpleNamespace(
        atlas_name=slab.atlas_name,
        orientation=slab.orientation,
        resolution=slab.resolution,
        shape=slab.annotation.shape,
        metadata=slab.metadata,
        structures=slab.structures,
        template=slab.template,
        annotation=slab.annotation,
    )
    asked: list[str] = []

    def brainglobe() -> Any:
        asked.append("made")
        return own

    def read(atlas: Any, name: str) -> np.ndarray:
        return np.asarray(getattr(atlas, name))

    held = HeldAtlas(facts_of(own), brainglobe, read)
    with slab_job(held, positions=POSITIONS) as job:
        atlas = job.atlas
        assert atlas.held is held
        assert atlas.tree.acronym[STR] == "STR" and atlas.orientation == "asr"
        assert atlas.shape == slab.annotation.shape
        atlas.add_image("mine", np.ones(atlas.shape, np.float32))
        assert atlas.brainglobe is own
        assert asked == ["made"]
        assert "mine" in atlas_images(atlas.brainglobe)
        atlas.add_image("another", np.zeros(atlas.shape, np.float32))
        assert "another" in atlas_images(atlas.brainglobe) and "another" in atlas.images
