"""The outlines the QuPath and Fiji exports write: how their coordinates are rounded and how a
mask becomes closed rings in file pixels."""

from __future__ import annotations

import numpy as np

from langslice.job.exports.region_outlines import rings, rounded


def test_coordinates_round_as_python_rounds_them() -> None:
    """Vector rounding agrees with ``round(value, 2)`` on every value, the values on and next
    to a halfway point included, where float arithmetic alone would pick the other side."""
    generator = np.random.default_rng(0)
    steps = np.arange(0, 20000) * 0.005
    values = np.concatenate(
        [
            generator.random(50000) * 5000.0,
            steps,
            np.nextafter(steps, np.inf),
            np.nextafter(steps, -np.inf),
            np.array([2.675, 1.005, 0.285, 1.115, 8.325, 0.125, 0.375]),
        ]
    )
    expected = np.array([round(float(value), 2) for value in values])
    assert np.array_equal(rounded(values), expected)


def test_a_mask_becomes_closed_rings_in_file_pixels() -> None:
    """A square with a square hole is one polygon: the outer ring, then the hole, each ring a
    closed array of pixel centres scaled to the file with the window's origin added."""
    mask = np.zeros((12, 12), dtype=bool)
    mask[1:11, 1:11] = True
    mask[4:8, 4:8] = False
    polygons = rings(mask, (2.0, 3.0), (5, 7))
    assert len(polygons) == 1
    outer, hole = polygons[0]
    for ring in (outer, hole):
        assert ring.shape[1] == 2
        assert np.array_equal(ring[0], ring[-1])
    assert outer.dtype == np.float64
    corners = {tuple(point) for point in outer.tolist()}
    assert corners == {((x + 5 + 0.5) * 2.0, (y + 7 + 0.5) * 3.0) for x in (1, 10) for y in (1, 10)}
    low = ((3 + 5 + 0.5) * 2.0, (3 + 7 + 0.5) * 3.0)
    high = ((8 + 5 + 0.5) * 2.0, (8 + 7 + 0.5) * 3.0)
    assert (hole >= low).all() and (hole <= high).all()
