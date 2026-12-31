"""Outputs of STalign 2.0, recorded once on small fixed inputs.

``tests/data/vendored`` holds what the published STalign (JEFworks-Lab 8a84bf1f, its
pure-torch engine on the CPU at float64) gave when rasterizing cells, with those inputs.
LangSlice's cell density images are compared against them, so the comparison needs no
STalign package.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent / "data" / "vendored"


def recorded(name: str) -> dict[str, np.ndarray]:
    """The arrays of one recorded case, by its file's stem."""
    with np.load(FOLDER / f"{name}.npz") as held:
        return {key: held[key] for key in held.files}
