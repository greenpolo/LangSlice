"""LIBRARY.md's worked example stays in step with the library it calls."""

from __future__ import annotations

import inspect

from langslice import engines
from langslice.handle.reference import PIECE_EXAMPLE, library_text
from langslice.library.masks import AtlasMask, SectionMask
from langslice.library.section import Section
from langslice.tools.descriptions.door_text import SCRIPTING


def test_library_ends_with_the_piece_example_for_its_job(tmp_path):
    text = library_text(str(tmp_path))
    assert text.rstrip().endswith("```")
    assert f'langslice.open_job(r"{tmp_path}")' in text.split("## Worked example")[-1]


def test_the_piece_example_calls_what_the_library_has():
    assert "split_um" in inspect.signature(SectionMask.pieces).parameters
    assert hasattr(AtlasMask, "grow") and hasattr(AtlasMask, "from_regions")
    assert "tissue" in inspect.signature(Section.initial_transform).parameters
    assert "moves" in inspect.signature(Section.pieces_deformation).parameters
    for name in ("mask", "atlas_mask", "start", "transform"):
        assert name in inspect.signature(engines.elastix).parameters
    assert "mask" in inspect.signature(engines.fireants).parameters
    for call in ("SectionMask.pieces(", "initial_transform(", "pieces_deformation("):
        assert call in PIECE_EXAMPLE


def test_the_launch_paragraph_names_the_pieces_route():
    paragraph = SCRIPTING.format(folder="F", python="py", install="pip", machine="a GPU", slots=2)
    assert "pieces_deformation" in paragraph
    assert "F/LIBRARY.md` ends with these steps" in paragraph
