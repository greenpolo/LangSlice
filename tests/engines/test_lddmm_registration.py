"""``LDDMMRegistration``: STalign's 2-D LDDMM on LangSlice's pieces. Its map,
its regularizer's weight and its steps are STalign's recorded on the same
images (``tests/vendored.py``), with every pixel weighed alike and with
STalign's two mixture weightings, with the affine refitted and with landmark pairs,
on synthetic blobs and on a real Nissl plate, and its 3-D-to-slice fit
of a volume; STalign's plane search grid is ``planes_near``'s; its
transform is a ``VelocityTransform`` whose inverse undoes it."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from langslice.core.atlas.planes import SlicePlane
from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform, CompositeTransform
from langslice.core.maps.section_maps import SWAP
from langslice.engines.lddmm.engine import LDDMMRegistration
from langslice.engines.registration import explained_variance, planes_near
from langslice.engines.stackfit import VelocityField
from langslice.engines.stackfit.velocity import VelocityTransform
from langslice.engines.stalign_fit.mixture import StalignMixture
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
    ("name", "mixture"),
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
def test_the_fit_is_stalign_s(name: str, mixture: str) -> None:
    case = recorded(f"stalign_lddmm_{name}")
    fixed = case["fixed"]
    sorter = None if mixture == "none" else StalignMixture(mixture, spreads=SPREADS)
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
        assert sorter.matching is not None
        assert float(np.abs(sorter.matching - case["matching_weights"]).max()) < 1e-3
        assert float(sorter.matching.min()) < 0.99


def test_landmarks_without_their_pairs_are_refused() -> None:
    case = recorded("stalign_lddmm_blobs_warp_none")
    fixed = _image(case["fixed"], case["fixed_rows_um"], case["fixed_cols_um"])
    moving = _image(case["moving"], case["moving_rows_um"], case["moving_cols_um"])
    lone = LDDMMRegistration(iterations=1, device="cpu", fixed_points=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="same pairs"):
        lone.register(fixed, moving)


def _landmark_fit(sd_um: float | np.ndarray, iterations: int = 0) -> np.ndarray:
    """The recorded landmark case's map, fitted with *sd_um* per pair (its full steps for 0)."""
    case = recorded("stalign_lddmm_blobs_landmarks_warp")
    method = LDDMMRegistration(
        kernel_um=float(case["kernel_um"]),
        displacement_um=float(case["displacement_um"]),
        iterations=iterations or int(case["iterations"]),
        device="cpu",
        mixture=StalignMixture("classic", spreads=SPREADS),
        fixed_points=case["points_fixed_row_col"][:, ::-1],
        moving_points=case["points_moving_row_col"][:, ::-1],
        landmark_sd_um=sd_um,
    )
    result = method.register(
        _image(case["fixed"], case["fixed_rows_um"], case["fixed_cols_um"]),
        _image(case["moving"], case["moving_rows_um"], case["moving_cols_um"]),
    )
    return result.transform.transform_points(_pixels(case))


def test_a_spread_per_landmark_pair_weighs_each_pair_on_its_own() -> None:
    case = recorded("stalign_lddmm_blobs_landmarks_warp")
    count = len(case["points_fixed_row_col"])
    sd = float(case["landmark_sd_um"])
    one = _landmark_fit(sd)
    assert np.allclose(_landmark_fit(np.full(count, sd)), one, atol=1e-9)
    looser = np.full(count, sd)
    looser[0] = sd * 1e6
    assert float(np.abs(_landmark_fit(looser) - one).max()) > 1e-3
    with pytest.raises(ValueError, match="one per pair"):
        _landmark_fit(np.full(count + 1, sd), iterations=1)
    with pytest.raises(ValueError, match="one per pair"):
        _landmark_fit(np.zeros(count), iterations=1)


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


def test_a_volume_fitted_to_a_slice_is_stalign_s_3d_to_slice_fit() -> None:
    """The 3-D affine (with STalign's step control) and the 3-D warp of a
    synthetic volume fitted to a tilted slice of it, from a flat plane."""
    case = recorded("stalign_3d_to_slice")
    volume = recorded("stalign_volume")
    atlas = volume["atlas"].astype(np.float64) / np.mean(np.abs(volume["atlas"]))
    step = float(volume["atlas_step_um"])
    swapped = np.zeros((4, 4))
    swapped[0, 2] = swapped[1, 1] = swapped[2, 0] = step
    swapped[3, 3] = 1.0
    moving = Image(np.stack([atlas, (atlas - atlas.mean()) ** 2], -1), swapped)
    rows, cols = case["rows_um"], case["cols_um"]
    fixed = _image(case["target"], rows, cols)
    plane = np.linalg.inv(case["start"])
    spread = float(case["matching_sd"])
    sorter = StalignMixture(
        "classic",
        spreads=(spread, spread, spread),
        background_mean=0.0,
        artifact_mean=3.0,
    )
    method = LDDMMRegistration(
        kernel_um=float(case["kernel_um"]),
        displacement_um=float(case["displacement_um"]),
        iterations=int(case["iterations"]),
        matching_sd=spread,
        expand=1.25,
        mixture=sorter,
        starting_weight=sorter.starting_weight,
        refit_affine=True,
        affine_step_control=True,
        device="cpu",
    )
    result = method.register(fixed, moving, initial_transform=AffineTransform(plane[:, [2, 1, 3]]))
    grid_rows, grid_cols = np.meshgrid(rows, cols, indexing="ij")
    ours = result.transform.transform_points(np.stack([grid_cols, grid_rows], -1).reshape(-1, 2))
    theirs = case["map_um"].reshape(-1, 3)
    lifted = np.stack([np.zeros(grid_rows.size), grid_rows.ravel(), grid_cols.ravel()], 1)
    flat = lifted @ plane[:3, :3].T + plane[:3, 3]
    record = result.parameters["LDDMMRegistration"]
    assert record["regularizer_sd"] == pytest.approx(float(case["sigma_r"]), rel=1e-6)
    assert record["learning_rate"] == pytest.approx(float(case["step_v"]), rel=1e-9)
    assert float(np.abs(theirs - flat).max()) > 5.0
    assert float(np.abs(ours - theirs).max()) < 1e-3
    assert sorter.matching is not None
    assert float(np.abs(sorter.matching - case["matching_weights"]).max()) < 1e-3


def test_candidate_planes_are_stalign_s_grid_about_a_plane() -> None:
    planes = planes_near(SlicePlane(5.0, 1.0, -2.0))
    assert len(planes) == 27
    assert sorted({round(plane.position_mm, 9) for plane in planes}) == [4.7, 5.0, 5.3]
    assert {plane.pitch_deg for plane in planes} == {-5.0, 1.0, 7.0}
    assert {plane.yaw_deg for plane in planes} == {-8.0, -2.0, 4.0}
    assert explained_variance(np.arange(6.0)[:, None], 3.0 * np.arange(6.0)[:, None] + 1.0) == (
        pytest.approx(1.0)
    )


def test_a_fixed_image_in_millimetres_takes_the_same_step_and_bend_as_in_micrometres() -> None:
    case = recorded("stalign_lddmm_blobs_warp_none")
    moving = _image(case["moving"], case["moving_rows_um"], case["moving_cols_um"])
    method = LDDMMRegistration(kernel_um=200.0, displacement_um=60.0, iterations=6, device="cpu")
    rows, cols = case["fixed_rows_um"], case["fixed_cols_um"]
    in_um = method.register(_image(case["fixed"], rows, cols), moving)
    in_mm = method.register(
        _image(case["fixed"], rows / 1000.0, cols / 1000.0),
        moving,
        initial_transform=AffineTransform(np.diag([1000.0, 1000.0, 1.0])),
    )
    steps = [result.parameters["LDDMMRegistration"]["learning_rate"] for result in (in_um, in_mm)]
    assert steps[1] == pytest.approx(steps[0], rel=1e-3)
    points = _pixels(case)
    bent = in_um.transform.transform_points(points)
    assert float(np.abs(bent - points).max()) > 1.0
    again = in_mm.transform.transform_points(points / 1000.0)
    assert float(np.abs(again - bent).max()) < 1e-3


def _blob(shape: tuple[int, int], shift_px: int = 0) -> np.ndarray:
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    centre = (shape[0] / 2, shape[1] / 2 + shift_px)
    return np.exp(-((cols - centre[1]) ** 2 + (rows - centre[0]) ** 2) / 80.0).astype(np.float32)


def _atlas_plane(values: np.ndarray) -> Image:
    """*values* on a coronal plane 5 mm into a 3-D atlas, 20 um pixels."""
    return Image(values, np.array([[0, 0, 5000.0], [20.0, 0, 0], [0, 20.0, 0], [0, 0, 1]]))


MM_TO_ATLAS = AffineTransform(np.array([[0, 0, 5000.0], [1000.0, 0, 0], [0, 1000.0, 0], [0, 0, 1]]))


@pytest.mark.parametrize("given", ["image", "array"])
def test_a_moving_mask_is_read_on_an_atlas_plane(given: str) -> None:
    fixed = Image.from_spacing(_blob((40, 50)), [0.01, 0.01])
    plane = _atlas_plane(_blob((30, 45), 2))
    kept = np.ones((30, 45), np.float32)
    kept[:, :5] = 0.0
    mask = plane.with_array(kept) if given == "image" else kept
    result = LDDMMRegistration(iterations=2, device="cpu").register(
        fixed, plane, initial_transform=MM_TO_ATLAS, moving_mask=mask
    )
    assert np.isfinite(result.transform.transform_points(np.array([[0.2, 0.2]]))).all()


def test_a_moving_mask_under_a_shift_stays_on_the_moving_pixels() -> None:
    from langslice.engines.lddmm.engine import _frame, _moving_weight

    fixed = Image.from_spacing(_blob((40, 50)), [10.0, 10.0])
    moving = Image.from_spacing(_blob((40, 50)), [10.0, 10.0])
    shift = AffineTransform(np.array([[1.0, 0, 50.0], [0, 1, 0], [0, 0, 1]]))
    kept = np.zeros((40, 50))
    kept[:, :25] = 1.0
    weight = _moving_weight(kept, moving, shift, fixed, _frame(fixed, moving, shift))
    assert weight is not None
    assert np.array_equal(weight, kept)


def test_a_taper_of_zero_on_an_atlas_plane_keeps_the_fitted_affine() -> None:
    from langslice.job.section import _tapered

    fixed = Image.from_spacing(_blob((40, 50)), [0.01, 0.01])
    plane = _atlas_plane(_blob((40, 50), 2))
    result = LDDMMRegistration(iterations=5, refit_affine=True, device="cpu").register(
        fixed, plane, initial_transform=MM_TO_ATLAS
    )
    assert isinstance(result.transform, CompositeTransform)
    warp, *rest = result.transform.transforms
    assert isinstance(warp, VelocityTransform)
    affine_only = CompositeTransform(tuple(rest)).transform_points(
        fixed.index_to_physical(fixed.index_grid())
    )
    untapered = _tapered(result.transform, fixed, np.zeros(fixed.shape))
    assert np.allclose(untapered, affine_only, atol=1e-6)


def test_a_stack_s_slices_are_never_shrunk() -> None:
    from langslice.engines.lddmm.stack import StackLDDMMRegistration

    method = StackLDDMMRegistration(
        iterations=(1,), moving_shrink_factors=((1, 1, 1),), fixed_shrink_factors=((2, 1, 1),)
    )
    volume = Image.from_spacing(np.zeros((4, 8, 8), np.float32), [10.0, 10.0, 10.0])
    with pytest.raises(ValueError, match="never shrunk"):
        method.register(volume, volume)
