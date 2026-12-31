"""Pieces of tissue each carried by its own map, the ground between by a flow that never folds."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.geometry.polyaffine import Polyaffine
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.stack.deformable_record import jacobian_determinant
from langslice.core.stack.flags import FitFlag
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTION = "s1.png"


def _turned(degrees: float, centre: tuple[float, float]) -> np.ndarray:
    """The 3x3 turn by *degrees* about *centre*, in grid pixels."""
    angle = np.deg2rad(degrees)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    matrix = np.eye(3)
    matrix[:2, :2] = turn
    matrix[:2, 2] = np.asarray(centre) - turn @ np.asarray(centre)
    return matrix


def _grid(height: int, width: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    return np.stack([x, y], axis=-1)


def _ellipses(height: int, width: int) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Two long pieces side by side, a gap between, and their centres."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    centres = [(0.3 * width, 0.5 * height), (0.72 * width, 0.5 * height)]
    left = ((x - centres[0][0]) / (0.17 * width)) ** 2 + ((y - centres[0][1]) / (0.1 * height)) ** 2
    right = ((x - centres[1][0]) / (0.12 * width)) ** 2 + (
        (y - centres[1][1]) / (0.3 * height)
    ) ** 2
    return left < 1, right < 1, centres


def test_one_piece_with_one_affine_is_that_affine_and_its_inverse() -> None:
    height, width = 120, 160
    inside = np.zeros((height, width), dtype=bool)
    inside[30:90, 40:120] = True
    stretched = np.array([[1.1, 0.05, 4.0], [0.0, 0.95, -3.0], [0.0, 0.0, 1.0]])
    affine = _turned(93.0, (80.0, 60.0)) @ stretched
    flow = Polyaffine.of([inside], [affine])
    grid = _grid(height, width)
    expected = grid @ affine[:2, :2].T + affine[:2, 2]
    assert np.allclose(flow.carry(grid), expected, atol=1e-9)
    assert np.allclose(flow.carry(expected, inverse=True), grid, atol=1e-9)


def test_pieces_turned_5_and_93_degrees_hold_their_affines_never_fold_and_invert() -> None:
    height, width = 300, 400
    left, right, centres = _ellipses(height, width)
    affines = [_turned(93.0, centres[0]), _turned(5.0, centres[1])]
    affines[1][:2, 2] += [6.0, -4.0]
    flow = Polyaffine.of([left, right], affines)
    grid = _grid(height, width)
    carried = flow.carry(grid)
    for inside, affine in zip((left, right), affines, strict=True):
        own = grid @ affine[:2, :2].T + affine[:2, 2]
        assert np.abs(carried - own)[inside].max() < 0.05
    determinant = jacobian_determinant((carried - grid).astype(np.float32), 1.0)
    assert determinant.min() > 0
    back = flow.carry(grid, inverse=True)
    assert np.abs(flow.carry(back) - grid).max() < 1.0


def test_a_section_s_pieces_turned_apart_are_one_warp_with_no_fold_and_no_flag() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        left, right, centres = _ellipses(height, width)
        to_native = np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]])
        moves = [
            (left, (to_native @ _turned(93.0, centres[0]))[:2]),
            (right, (to_native @ _turned(5.0, centres[1]))[:2]),
        ]
        registration = section.pieces_deformation(moves)
        record = registration.warp.record
        assert jacobian_determinant(record.field_mm, record.mm_per_px).min() > 0
        assert record.diagnostics["fold_fraction"] == 0
        assert record.diagnostics["inverse_consistency_mm"]["max"] < record.mm_per_px
        codes = {flag["code"] for flag in record.diagnostics["flags"]}
        assert not codes & {FitFlag.FOLDS, FitFlag.DISPLACEMENT_OUTSIZED}
        made = np.asarray(registration.map)
        grid = np.concatenate([_grid(height, width), np.ones((height, width, 1))], axis=-1)
        for inside, (_, matrix) in zip((left, right), moves, strict=True):
            assert np.abs(made - grid @ matrix.T)[inside].max() < 0.05
        assert job.write([registration]).ok


def test_a_piece_carried_by_a_map_of_its_own_keeps_that_map_and_bad_moves_are_refused() -> None:
    from scipy import ndimage

    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        left, right, centres = _ellipses(height, width)
        to_native = np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]])
        grid = np.concatenate([_grid(height, width), np.ones((height, width, 1))], axis=-1)
        bent = grid @ to_native[:2].T
        bent[..., 1] += 1.5 * np.sin(grid[..., 0] / 15.0)
        turned = (to_native @ _turned(20.0, centres[1]))[:2]
        registration = section.pieces_deformation([(left, bent), (right, turned)])
        made = np.asarray(registration.map)
        inner = np.asarray(ndimage.binary_erosion(left, iterations=3), dtype=bool)
        assert np.abs(made - bent)[inner].max() < 0.05
        assert np.abs(made - grid @ turned.T)[right].max() < 0.05
        assert registration.warp.record.diagnostics["fold_fraction"] == 0
        whole = np.ones((height, width), dtype=bool)
        mirrored = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        for moves, why in (
            ([], "at least one"),
            ([(whole, np.eye(2))], "2x3"),
            ([(whole, np.full((2, 3), np.nan))], "finite"),
            ([(whole, mirrored)], "mirrors"),
            ([(np.zeros_like(whole), turned)], "no pixels"),
        ):
            with pytest.raises(RefusedError, match=why) as refused:
                section.pieces_deformation(moves)
            assert refused.value.code == RefusalCode.BAD_ARGUMENT
