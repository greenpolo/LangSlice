"""A cased line laid on a picture: blended only where it falls, black on pale and white on dark."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.pictures.lines import border_core, cased_coverage, lay_cased

SHAPE = (120, 160)


def picture(seed: int) -> np.ndarray:
    """A picture of every value a pixel can hold."""
    return np.random.default_rng(seed).integers(0, 256, (*SHAPE, 3), dtype=np.uint8)


def outline(seed: int) -> list[np.ndarray]:
    """Two closed outlines inside the picture."""
    rng = np.random.default_rng(seed)
    return [rng.uniform((10.0, 10.0), (150.0, 110.0), (12, 2)) for _ in range(2)]


@pytest.mark.parametrize("core", ["black", "white"])
@pytest.mark.parametrize("alpha", [1.0, 0.35])
def test_a_line_laid_where_it_falls_is_the_line_blended_into_every_pixel(
    core: str, alpha: float
) -> None:
    line, casing = cased_coverage(SHAPE, outline(3), 1.0)
    canvas = picture(5)
    laid = canvas.copy()
    lay_cased(laid, core, line, casing, alpha)
    whole = canvas.astype(np.float32)
    for coverage, white in ((casing, core == "black"), (line, core == "white")):
        weight = coverage[..., None] * alpha
        whole = whole * (1.0 - weight) + np.float32(255 * white) * weight
    assert np.array_equal(laid, np.rint(whole).astype(np.uint8))
    untouched = (line == 0) & (casing == 0)
    assert untouched.any() and np.array_equal(laid[untouched], canvas[untouched])


@pytest.mark.parametrize("seed", range(3))
def test_a_pale_picture_gets_black_lines_and_a_dark_one_white(seed: int) -> None:
    line, _casing = cased_coverage(SHAPE, outline(seed), 1.0)
    noise = np.random.default_rng(seed).integers(-40, 41, (*SHAPE, 3))
    for level, core in ((0.85, "black"), (0.15, "white")):
        rgb = np.clip(255 * level + noise, 0, 255).astype(np.uint8)
        assert border_core("auto", rgb, line) == core
