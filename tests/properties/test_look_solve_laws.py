"""A zoom's look is fitted by a solve of its own, which gives numpy's answers."""

from __future__ import annotations

from unittest import mock

import numpy as np
import pytest

from langslice.core.sections import native
from langslice.core.sections.native import fit_look, solve_positive_definite

ONE_ROUNDING = 2.0**-23
FEW = 1e-4


def systems(
    rows: int, cols: int, k: int, d: int, seed: int, ridge: float = 1e-3
) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel a covariance of a few samples plus *ridge* on its diagonal, and right sides:
    the systems a look's fit solves, some of them near singular."""
    rng = np.random.default_rng(seed)
    samples = rng.normal(size=(rows, cols, k + 1, k)) * rng.uniform(
        0.0, 0.5, size=(rows, cols, 1, 1)
    )
    samples[::3, ::2] = samples[::3, ::2, :, :1]
    centred = samples - samples.mean(axis=-2, keepdims=True)
    matrix = np.einsum("rcsi,rcsj->rcij", centred, centred) / k + ridge * np.eye(k)
    right = rng.normal(size=(rows, cols, k, d)) * 0.1
    return matrix.astype(np.float32), right.astype(np.float32)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("cores", [1, 8])
def test_the_solve_gives_numpys_answers(k: int, cores: int) -> None:
    """Every value is numpy's or the float32 next to it, and all but a few in a hundred thousand
    are numpy's, on one core and on bands solved at once."""
    matrix, right = systems(96, 700, k, 3, seed=k)
    with mock.patch.dict("os.environ", {"LANGSLICE_CPU_CORES": str(cores)}):
        solved = solve_positive_definite(matrix, right)
    numpys = np.linalg.solve(matrix, right)
    assert solved.dtype == numpys.dtype and solved.shape == numpys.shape
    off = np.abs(solved - numpys)
    assert np.all(off <= ONE_ROUNDING * np.maximum(np.abs(numpys), 2.0**-20))
    assert np.count_nonzero(off) <= solved.size * FEW


def test_matrices_that_are_not_positive_definite_are_numpys_to_solve() -> None:
    """A band holding an indefinite matrix is solved by numpy, and a singular one raises as
    numpy's solve does."""
    matrix, right = systems(40, 500, 3, 3, seed=7)
    matrix[11, 17] = np.diag([1.0, -2.0, 3.0]).astype(np.float32)
    assert np.array_equal(
        solve_positive_definite(matrix, right)[11], np.linalg.solve(matrix, right)[11]
    )
    matrix[30, 400] = 0.0
    with pytest.raises(np.linalg.LinAlgError):
        solve_positive_definite(matrix, right)


def test_no_rows_solve_to_no_rows() -> None:
    matrix, right = systems(0, 5, 3, 3, seed=1)
    assert solve_positive_definite(matrix, right).shape == (0, 5, 3, 3)


def test_a_looks_fit_is_the_fit_numpy_solves() -> None:
    """``fit_look``'s offset and gain, solved here, against the same fit solved by numpy."""
    rng = np.random.default_rng(3)
    guide = rng.uniform(0.0, 1.0, size=(180, 240, 3)).astype(np.float32)
    guide[:60] = guide[:60, :, :1]
    guide[60:90] = 0.25
    target = np.clip(guide[..., ::-1] * 0.7 + 0.1 + rng.normal(size=guide.shape) * 0.01, 0, 1)
    target = target.astype(np.float32)
    offset, gain = fit_look(target, guide)
    with mock.patch.object(native, "solve_positive_definite", np.linalg.solve):
        numpys_offset, numpys_gain = fit_look(target, guide)
    assert offset.dtype == numpys_offset.dtype and gain.dtype == numpys_gain.dtype
    assert np.allclose(gain, numpys_gain, rtol=0.0, atol=1e-7)
    assert np.allclose(offset, numpys_offset, rtol=0.0, atol=1e-7)
    assert np.count_nonzero(gain != numpys_gain) <= gain.size * FEW
    assert np.count_nonzero(offset != numpys_offset) <= offset.size * FEW
