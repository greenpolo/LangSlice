"""``StackLDDMMRegistration``: emlddmm's slice-matching fit on LangSlice's
pieces. Its stack affine, slice motions, matching weights, energy and map
are emlddmm's (``tests/vendored.py``), recorded on the synthetic job's stack
against the Allen Nissl at 200 um, for the five fits ``engines.emlddmm`` and
``emlddmm_plane`` run (warp, transform, both, the plane free with and
without a warp), with the warp bending out of the planes and on a black
slide with given spreads; its slice transform and grid flow invert."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform
from langslice.engines import StackLDDMMRegistration
from langslice.engines._lddmm.stack import SliceAffineTransform
from langslice.engines.stackfit import VelocityField
from tests.vendored import recorded

CASES = ("warp", "transform", "both", "free", "plane", "both_out_of_plane", "both_black")


def _image(values: np.ndarray, axes: list[np.ndarray]) -> Image:
    """A 3-D image over *axes*, physical axis k along array axis k."""
    affine = np.zeros((4, 4))
    affine[3, 3] = 1.0
    for k, axis in enumerate(axes):
        affine[k, 2 - k] = axis[1] - axis[0]
        affine[k, 3] = axis[0]
    return Image(values, affine)


def _method(case: dict[str, np.ndarray]) -> StackLDDMMRegistration:
    """The method with the recorded case's schedule and sorting."""

    def spread(key: str, default: float) -> float:
        return float(np.ravel(case[key])[0]) if key in case else default

    return StackLDDMMRegistration(
        kernel_um=float(case["cfg_a"][0]),
        velocity_spacing_um=float(case["cfg_dv"][0]),
        regularizer_sd=float(case["cfg_sigmaR"][0]),
        iterations=tuple(int(n) for n in case["cfg_n_iter"]),
        moving_shrink_factors=tuple(
            (int(a), int(b), int(c)) for a, b, c in case["cfg_downI"].astype(int)
        ),
        fixed_shrink_factors=tuple(
            (int(a), int(b), int(c)) for a, b, c in case["cfg_downJ"].astype(int)
        ),
        learning_rate=float(case["cfg_ev"][0]),
        warp_start=int(case["cfg_v_start"][0]),
        affine_learning_rate=float(case["cfg_eA"][0]),
        slice_learning_rate=float(case["cfg_eA2d"][0]),
        contrast_block=(
            int(case["cfg_local_contrast"][0][0]),
            int(case["cfg_local_contrast"][0][1]),
            int(case["cfg_local_contrast"][0][2]),
        ),
        background_mean=tuple(float(v) for v in np.ravel(case["muB"])),
        artifact_mean=tuple(float(v) for v in np.ravel(case["muA"])) if "muA" in case else None,
        lock_slice_axis=bool(case["lock_slice_axis"]),
        out_of_plane=bool(case["out_of_plane"]),
        up_vector=(0.0, -1.0, 0.0) if "up_vector" in case else None,
        matching_sd=spread("sigmaM", 1.0),
        background_sd=spread("sigmaB", 2.0),
        artifact_sd=spread("sigmaA", 5.0),
        device="cpu",
    )


@pytest.mark.parametrize("name", CASES)
def test_the_stack_fit_is_emlddmm_s(name: str) -> None:
    inputs = recorded("emlddmm_inputs")
    case = recorded(f"emlddmm_{name}")
    moving_axes = [inputs[f"xI{k}"] for k in range(3)]
    fixed_axes = [inputs[f"xJ{k}"] for k in range(3)]
    if "up_vector" in case:
        assert np.allclose(np.ravel(case["up_vector"]), (0.0, -1.0, 0.0))
    start = AffineTransform(np.linalg.inv(case["A0"]))
    result = _method(case).register(
        _image(inputs["J"][0].astype(np.float64), fixed_axes),
        _image(inputs["I"].astype(np.float64), moving_axes),
        initial_transform=start,
        fixed_mask=inputs["W0"].astype(np.float64),
    )
    record = result.parameters["StackLDDMMRegistration"]
    grid = np.stack(
        np.meshgrid(fixed_axes[0], fixed_axes[1][::4], fixed_axes[2][::4], indexing="ij"), -1
    )
    theirs = np.moveaxis(case["map_um"], 0, -1)
    moved = float(np.abs(theirs - start.transform_points(grid)).max())
    assert moved > 5.0
    assert float(np.abs(result.transform.transform_points(grid) - theirs).max()) < 1e-3 * moved
    assert np.abs(record["affine"] - case["A"]).max() < 1e-9
    assert np.abs(record["slice_affines"] - case["A2d"]).max() < 1e-6
    assert np.abs(record["matching_weights"] - case["WM"].astype(np.float32)).max() < 1e-3
    energy = case["energy"][:, 1:]
    assert np.abs(record["energy"][:, 2:] - energy).max() < 1e-6 * np.abs(energy).max()
    assert record["artifact_mean"] == pytest.approx(np.ravel(case["muA_used"]).tolist())


def test_a_slice_transform_moves_each_point_in_its_nearest_slice_and_inverts() -> None:
    turn = np.array([[0.0, -1.0, 10.0], [1.0, 0.0, -5.0], [0.0, 0.0, 1.0]])
    slices = SliceAffineTransform([0.0, 50.0], [np.eye(3), turn])
    points = np.array([[2.0, 3.0, 4.0], [49.0, 3.0, 4.0]])
    moved = slices.transform_points(points)
    assert np.allclose(moved, [[2.0, 3.0, 4.0], [49.0, 6.0, -2.0]])
    assert np.allclose(slices.inverse().transform_points(moved), points)


def test_a_flow_composed_on_its_grid_inverts_on_the_same_grid() -> None:
    field = VelocityField((0.0, 0.0, 0.0), (900.0, 600.0, 300.0), kernel_um=300.0, spacing_um=150.0)
    torch.manual_seed(0)
    with torch.no_grad():
        field.whitened_velocity.normal_(0.0, 400.0)
    transform = field.grid_transform()
    points = np.random.default_rng(0).uniform([100, 100, 50], [800, 500, 250], (50, 3))
    there = transform.transform_points(points)
    assert float(np.abs(there - points).max()) > 5.0
    assert np.allclose(transform.inverse().transform_points(there), points, atol=0.5)
