"""A cased line laid on a picture: blended only where it falls, and the picture it was."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.pictures.lines import (
    cased_coverage,
    composite_cased,
    lay_cased,
    pick_border_core,
)

SHAPE = (120, 160)


def picture(seed: int) -> np.ndarray:
    """A picture of every value a pixel can hold."""
    return np.random.default_rng(seed).integers(0, 256, (*SHAPE, 3), dtype=np.uint8)


def outline(seed: int) -> list[np.ndarray]:
    """Two closed outlines inside the picture."""
    rng = np.random.default_rng(seed)
    return [rng.uniform((10.0, 10.0), (150.0, 110.0), (12, 2)) for _ in range(2)]


def blended_everywhere(
    canvas: np.ndarray, core: str, line: np.ndarray, casing: np.ndarray, alpha: float
) -> np.ndarray:
    """The cased line blended into every pixel of *canvas*, covered or not."""
    whole = composite_cased(canvas.astype(np.float32), core, casing=casing, line=line, alpha=alpha)
    return np.rint(whole).astype(np.uint8)


@pytest.mark.parametrize("core", ["black", "white"])
@pytest.mark.parametrize("alpha", [1.0, 0.35])
@pytest.mark.parametrize("thickness", [0.5, 1.0, 3.0])
def test_a_line_laid_where_it_falls_is_the_line_blended_into_every_pixel(
    core: str, alpha: float, thickness: float
) -> None:
    line, casing = cased_coverage(SHAPE, outline(3), thickness=thickness)
    assert 0 < np.count_nonzero(casing) < casing.size
    canvas = picture(5)
    laid = canvas.copy()
    lay_cased(laid, core, line=line, casing=casing, alpha=alpha)
    assert np.array_equal(laid, blended_everywhere(canvas, core, line, casing, alpha))
    assert not np.array_equal(laid, canvas)


def test_a_line_that_covers_nothing_leaves_the_picture_as_it_was() -> None:
    empty = np.zeros(SHAPE, dtype=np.float32)
    canvas = picture(7)
    laid = canvas.copy()
    lay_cased(laid, "black", line=empty, casing=empty, alpha=1.0)
    assert np.array_equal(laid, canvas)


def test_a_line_is_laid_where_only_the_line_or_only_its_casing_covers() -> None:
    line = np.zeros(SHAPE, dtype=np.float32)
    casing = np.zeros(SHAPE, dtype=np.float32)
    line[10, 20] = 0.5
    casing[30, 40] = 0.25
    canvas = picture(9)
    laid = canvas.copy()
    lay_cased(laid, "white", line=line, casing=casing, alpha=1.0)
    assert np.array_equal(laid, blended_everywhere(canvas, "white", line, casing, 1.0))
    changed = np.argwhere((laid != canvas).any(axis=2))
    assert {tuple(at) for at in changed} == {(10, 20), (30, 40)}


@pytest.mark.parametrize("seed", range(3))
def test_a_pale_picture_gets_black_lines_and_a_dark_one_white(seed: int) -> None:
    line, _casing = cased_coverage(SHAPE, outline(seed), thickness=1.0)
    noise = np.random.default_rng(seed).integers(-40, 41, (*SHAPE, 3))
    for level, core in ((0.85, "black"), (0.15, "white")):
        rgb = np.clip(255 * level + noise, 0, 255).astype(np.uint8)
        assert pick_border_core(rgb, line) == core
