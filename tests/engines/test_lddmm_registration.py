"""``LDDMMRegistration``: STalign's 2-D LDDMM on LangSlice's pieces. Its map,
its regularizer's weight and its steps are STalign's recorded on the same
images (``tests/vendored.py``), with every pixel weighed alike and with
STalign's two sortings, with the affine refitted and with landmark pairs,
on synthetic blobs and on a real Nissl plate; its
transform is a ``VelocityTransform`` whose inverse undoes it."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform, CompositeTransform
from langslice.engines._lddmm.engine import LDDMMRegistration
from langslice.engines._stalign.settings import SWAP
from langslice.engines._stalign.sorting import StalignSorting
from langslice.engines.stackfit import VelocityField
from langslice.engines.stackfit.velocity import VelocityTransform
from tests.vendored import recorded

SPREADS = (1.0, 2.0, 5.0)


def _image(values: np.ndarray, rows_um: np.ndarray, cols_um: np.ndarray) -> Image:
    """A ``(C, H, W)`` image on pixel centres *rows_um*, *cols_um*, in (x, y) um."""
    affine = np.array(
        [
            [cols_um[1] - cols_um[0], 0.0, cols_um[0]],
            [0.0, rows_um[1] - rows_um[0], rows_um[0]],
            [0.0, 0.0, 1.0],
        ]
    )
    return Image(np.moveaxis(values, 0, -1), affine)


def _pixels(case: dict[str, np.ndarray]) -> np.ndarray:
    """Every fixed pixel's (x, y) um."""
    rows, cols = np.meshgrid(case["fixed_rows_um"], case["fixed_cols_um"], indexing="ij")
    return np.stack([cols, rows], -1).reshape(-1, 2)


@pytest.mark.parametrize(
    ("name", "sorting"),
    [
        ("blobs_warp_none", "none"),
        ("blobs_warp_classic", "classic"),
        ("blobs_warp_em", "em"),
        ("blobs_both_classic", "classic"),
        ("blobs_both_em", "em"),
        ("blobs_landmarks_warp", "classic"),
        ("blobs_landmarks_both", "classic"),
        ("plate_warp_classic", "classic"),
        ("plate_both_classic", "classic"),
    ],
)
def test_the_fit_is_stalign_s(name: str, sorting: str) -> None:
    case = recorded(f"stalign_lddmm_{name}")
    fixed = case["fixed"]
    sorter = None if sorting == "none" else StalignSorting(sorting, fixed, spreads=SPREADS)
    pairs = "points_moving_row_col" in case
    method = LDDMMRegistration(
        kernel_um=float(case["kernel_um"]),
        displacement_um=float(case["displacement_um"]),
        iterations=int(case["iterations"]),
        device="cpu",
        mixture=sorter,
        starting_weight=1.0 if sorter is None else sorter.starting_weight,
        refit_affine="both" in name,
        fixed_points=case["points_fixed_row_col"][:, ::-1] if pairs else None,
        moving_points=case["points_moving_row_col"][:, ::-1] if pairs else None,
        landmark_sd_um=float(case["landmark_sd_um"]) if pairs else 20.0,
    )
    start = case["start_row_col"] if "start_row_col" in case else np.eye(3)
    result = method.register(
        _image(fixed, case["fixed_rows_um"], case["fixed_cols_um"]),
        _image(case["moving"], case["moving_rows_um"], case["moving_cols_um"]),
        initial_transform=AffineTransform(SWAP @ np.linalg.inv(start) @ SWAP),
    )
    points = _pixels(case)
    ours = result.transform.transform_points(points)[:, ::-1]
    theirs = case["map_row_col_um"].reshape(-1, 2)
    record = result.parameters["LDDMMRegistration"]
    assert record["regularizer_sd"] == pytest.approx(float(case["sigma_r"]), rel=1e-6)
    assert record["learning_rate"] == pytest.approx(float(case["step_v"]), rel=1e-6)
    if "both" in name:
        rates = (float(case["step_l"]), float(case["step_t"]))
        assert record["affine_learning_rate"] == pytest.approx(rates, rel=1e-6)
    assert float(np.abs(theirs - points[:, ::-1]).max()) > 1.0
    assert float(np.abs(ours - theirs).max()) < 1e-3
    if sorter is not None:
        assert float(np.abs(sorter.matching - case["matching_weights"]).max()) < 1e-3
        assert float(sorter.matching.min()) < 0.99


def test_landmarks_without_their_pairs_are_refused() -> None:
    case = recorded("stalign_lddmm_blobs_warp_none")
    fixed = _image(case["fixed"], case["fixed_rows_um"], case["fixed_cols_um"])
    moving = _image(case["moving"], case["moving_rows_um"], case["moving_cols_um"])
    lone = LDDMMRegistration(iterations=1, device="cpu", fixed_points=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="same pairs"):
        lone.register(fixed, moving)


def test_the_transform_is_the_initial_after_a_velocity_transform_that_inverts() -> None:
    case = recorded("stalign_lddmm_blobs_warp_none")
    initial = AffineTransform(np.array([[1.0, 0.02, 3.0], [-0.02, 1.0, -2.0], [0.0, 0.0, 1.0]]))
    method = LDDMMRegistration(kernel_um=200.0, displacement_um=60.0, iterations=6, device="cpu")
    result = method.register(
        _image(case["fixed"], case["fixed_rows_um"], case["fixed_cols_um"]),
        _image(case["moving"], case["moving_rows_um"], case["moving_cols_um"]),
        initial_transform=initial,
    )
    assert isinstance(result.transform, CompositeTransform)
    first, last = result.transform.transforms
    assert isinstance(first, VelocityTransform) and last is initial
    points = np.random.default_rng(0).uniform(50.0, 400.0, (40, 2))
    moved = first.transform_points(points)
    assert float(np.abs(moved - points).max()) > 0.1
    assert np.allclose(first.inverse().transform_points(moved), points, atol=1e-6)


def test_a_velocity_field_hands_on_its_transform() -> None:
    field = VelocityField((0.0, 0.0), (60.0, 40.0), kernel_um=10.0, dtype=torch.float64)
    with torch.no_grad():
        field.whitened_velocity.normal_(0.0, 5.0)
    points = np.random.default_rng(1).uniform(0.0, 40.0, (30, 2))
    ours = field.transform().transform_points(points)
    theirs = field.transform_points(torch.from_numpy(points)).detach().numpy()
    assert np.allclose(ours, theirs, atol=1e-12)
