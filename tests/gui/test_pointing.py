"""What the agent's words point at: the regions they name, with the words that named them."""

from __future__ import annotations

from langslice.gui.watch.pointing import pointed


class Atlas:
    """An atlas with three regions, as the BrainGlobe atlas lists them."""

    structures = (
        {"id": 1, "acronym": "HIP", "name": "Hippocampal region"},
        {"id": 2, "acronym": "CB", "name": "Cerebellum"},
        {"id": 3, "acronym": "CA1", "name": "Field CA1"},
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
