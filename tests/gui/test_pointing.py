"""What the agent's words point at: the regions they name, with the words that named them."""

from __future__ import annotations

import numpy as np

from langslice.core.atlas.atlas import BrainAtlas, Structure
from langslice.gui.watch.pointing import pointed
from tests.allen_slab import toy_atlas


def Atlas() -> BrainAtlas:
    """An atlas with three regions, as the BrainGlobe atlas lists them."""
    named = ((1, "HIP", "Hippocampal region"), (2, "CB", "Cerebellum"), (3, "CA1", "Field CA1"))
    return toy_atlas(
        np.zeros((2, 2, 2)),
        structures=tuple(
            Structure(
                id=sid, acronym=acronym, name=name, structure_id_path=[sid], rgb_triplet=[0] * 3
            )
            for sid, acronym, name in named
        ),
    )


ATLAS = Atlas()


def test_the_regions_named_come_with_their_words_and_names() -> None:
    found = pointed(
        "The hippocampal arch in s002 sits too high; CA1 and the cerebellar lobules too.",
        ["s001", "s002"],
        ATLAS,
    )
    assert found.sections == ["s002"]
    assert found.regions == ["HIP", "CA1", "CB"]
    assert found.region_words == ["hippocampal", "CA1", "cerebellar"]
    assert found.region_names == ["Hippocampal region", "Field CA1", "Cerebellum"]


def test_words_without_an_atlas_name_no_region() -> None:
    found = pointed("The hippocampus is fine.", ["s001"], None)
    assert found.regions == found.region_words == found.region_names == []
