"""A warp that carries a piece of tissue past the edge of the section's grid: the piece is drawn
where the warp puts it, not cut off at the linear placement's edge."""

from __future__ import annotations

import numpy as np
from PIL import Image

from langslice.core.stack.record_fields import (
    BEYOND_GRID,
    warp_padding,
    warp_section_image,
    warp_source_points,
)
from tests.slab_job import POSITIONS, slab_job

SECTION = "s1.png"
PIECE_COLUMNS = 8
PUSH_PX = 12.0


def test_a_piece_pushed_past_the_grid_edge_is_drawn_where_the_warp_puts_it() -> None:
    with slab_job(positions=POSITIONS) as job:
        assert job.write([job.section(SECTION).fixed_space(size=32).proposal(affine=np.eye(3))]).ok
        section = job.section(SECTION)
        width, height = section.fixed_size
        xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height))
        grid = np.stack([xs, ys, np.ones_like(xs)], axis=-1)
        to_native = np.asarray(section.fixed_to_moving)
        native = grid @ to_native.T
        piece = (slice(height // 3, 2 * height // 3), slice(width - PIECE_COLUMNS, width))
        native[piece] += to_native[:, 0] * PUSH_PX
        record = section.deformation_from(native).stored.warp.record
        size = (int(record.section_size[0]), int(record.section_size[1]))

        left, top, right, bottom = warp_padding(record, size)
        assert right >= PUSH_PX - 1
        assert left == top == bottom == 0

        values = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        values[piece] = 255
        image = Image.fromarray(values)
        clipped = np.asarray(warp_section_image(image, record))
        drawn = np.asarray(warp_section_image(image, record, (left, top, right, bottom)))
        assert drawn.shape[1] == size[0] + right
        beyond = drawn[:, size[0] :, 0]
        assert (beyond > 128).sum() >= 0.8 * PIECE_COLUMNS * (height // 3)
        assert np.array_equal(drawn[:, : size[0]], clipped)

        row = float(height // 2)
        landed = float(width - 1 + PUSH_PX)
        empty = float(width + PUSH_PX + 6)
        sx, sy = warp_source_points(record, size, np.array([landed, empty]), np.array([row, row]))
        assert abs(sx[0] - (width - 1)) < 1.0
        assert abs(sy[0] - row) < 1.0
        assert sx[1] == BEYOND_GRID.nowhere
