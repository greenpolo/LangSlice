"""``LDDMMRegistration``: STalign's 2-D LDDMM on LangSlice's pieces. Its map,
its regularizer's weight and its step are vendored STalign's on the same
images, with every pixel weighed alike and with STalign's two sortings; its
transform is a ``VelocityTransform`` whose inverse undoes it."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from langslice._vendor.stalign import _lddmm, _transforms
from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform, CompositeTransform
from langslice.engines._lddmm.engine import LDDMMRegistration
from langslice.engines._stalign.sorting import StalignSorting
from langslice.engines.stackfit import VelocityField
from langslice.engines.stackfit.velocity import VelocityTransform

STEPS = 64
SPREADS = (1.0, 2.0, 5.0)


def _blobs(height: int, width: int, step_um: float, shift_um: float) -> np.ndarray:
    """``(2, H, W)``: two smooth blobs on pixels *step_um* apart and their
    squared deviation, the blobs moved *shift_um* along the rows."""
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float64) * step_um
    picture = np.exp(-((rows - 180.0 - shift_um) ** 2 + (cols - 200.0) ** 2) / 6000.0)
    picture += 0.6 * np.exp(-((rows - 300.0) ** 2 + (cols - 330.0 - shift_um) ** 2) / 4000.0)
    return np.stack([picture, (picture - picture.mean()) ** 2])


def _image(values: np.ndarray, step_um: float) -> Image:
    return Image(np.moveaxis(values, 0, -1), np.diag([step_um, step_um, 1.0]))


def _axes(values: np.ndarray, step_um: float) -> list[np.ndarray]:
    return [np.arange(values.shape[1]) * step_um, np.arange(values.shape[2]) * step_um]


def _theirs(moving: np.ndarray, fixed: np.ndarray, mixture: object) -> tuple[np.ndarray, dict]:
    """Vendored STalign's map at every fixed pixel (row, col um), one more
    step than ours (it returns the velocity its last step read)."""
    fit = _lddmm.LDDMM(
        _axes(moving, 20.0),
        moving,
        _axes(fixed, 10.0),
        fixed[:1],
        a=200.0,
        nt=4,
        niter=STEPS + 1,
        epL=0.0,
        epT=0.0,
        prefit=False,
        draw=False,
        sigma_disp=60.0,
        mixture=mixture,
    )
    rows, cols = np.meshgrid(*_axes(fixed, 10.0), indexing="ij")
    query = torch.as_tensor(np.stack([rows, cols], -1).reshape(-1, 1, 2))
    mapped = _transforms.build_transform(fit["xv"], fit["v"], fit["A"], direction="b", XJ=query)
    return mapped.numpy()[:, 0], fit


@pytest.mark.parametrize("sorting", ["none", "classic", "em"])
def test_the_fit_is_vendored_stalign_s(sorting: str) -> None:
    moving = _blobs(24, 28, 20.0, 0.0)
    fixed = _blobs(44, 52, 10.0, 30.0)
    mixture = {"none": {"classes": "M"}, "classic": None, "em": "em"}[sorting]
    theirs, fit = _theirs(moving, fixed, mixture)
    sorter = None if sorting == "none" else StalignSorting(sorting, fixed[:1], spreads=SPREADS)
    method = LDDMMRegistration(
        kernel_um=200.0,
        displacement_um=60.0,
        iterations=STEPS,
        device="cpu",
        mixture=sorter,
        starting_weight=1.0 if sorter is None else sorter.starting_weight,
    )
    result = method.register(_image(fixed[:1], 10.0), _image(moving, 20.0))
    rows, cols = np.meshgrid(*_axes(fixed, 10.0), indexing="ij")
    points = np.stack([cols, rows], -1).reshape(-1, 2)
    ours = result.transform.transform_points(points)[:, ::-1]
    record = result.parameters["LDDMMRegistration"]
    assert record["regularizer_sd"] == pytest.approx(fit["settings"]["sigmaR"], rel=1e-6)
    assert record["learning_rate"] == pytest.approx(fit["settings"]["epV"], rel=1e-6)
    assert float(np.abs(theirs - points[:, ::-1]).max()) > 1.0
    assert float(np.abs(ours - theirs).max()) < 1e-3
    if sorter is not None:
        assert float(np.abs(sorter.matching - fit["WM"].numpy()).max()) < 1e-3
        assert float(sorter.matching.min()) < 0.99


def test_the_transform_is_the_initial_after_a_velocity_transform_that_inverts() -> None:
    moving = _blobs(24, 28, 20.0, 0.0)
    fixed = _blobs(44, 52, 10.0, 30.0)
    initial = AffineTransform(np.array([[1.0, 0.02, 3.0], [-0.02, 1.0, -2.0], [0.0, 0.0, 1.0]]))
    method = LDDMMRegistration(kernel_um=200.0, displacement_um=60.0, iterations=6, device="cpu")
    result = method.register(
        _image(fixed[:1], 10.0), _image(moving, 20.0), initial_transform=initial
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
