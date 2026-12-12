"""The atlas a script reads in full: its region tree, acronyms for any label
image, coarser volumes, and BrainGlobe's own object."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import Refused
from tests.synthetic_job import POSITIONS, synthetic_job


def test_the_atlas_gives_its_tree_acronyms_and_coarser_volumes() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        atlas = job.atlas
        tree = atlas.tree
        ctx = next(sid for sid, name in tree.acronym.items() if name == "CTX")
        assert tree.parent[ctx] in tree.acronym and ctx in tree.children(tree.parent[ctx])
        labels = np.asarray(atlas.volume("annotation"))[0]
        named = atlas.acronyms(labels)
        assert named.shape == labels.shape and "CTX" in set(named.ravel().tolist())
        whole = atlas.volume("template")
        coarse = atlas.volume("template", um=100.0)
        assert all(c <= w for c, w in zip(coarse.shape, whole.shape, strict=True))
        assert coarse.shape[1] == whole.shape[1] // 2
        assert atlas.brainglobe is not None
        with pytest.raises(Refused):
            atlas.volume("annotation", um=100.0)
