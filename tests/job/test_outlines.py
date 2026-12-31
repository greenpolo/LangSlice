"""The outlines the QuPath and Fiji exports write: how a mask becomes closed rings in file
pixels."""

from __future__ import annotations

import numpy as np

from langslice.job.exports.outlines import rings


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
