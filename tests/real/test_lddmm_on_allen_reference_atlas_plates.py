"""LDDMM from ``stackfit``'s pieces on real tissue: six Nissl plates of the
Allen Reference Atlas.

Each plate stands at Allen's position and cutting angles and is fitted in
its plane by Elastix; the velocity field is fitted from there, against the
atlas's Nissl image. Allen's alignment (``tests/allen_plates``) is linear,
so a bend has no answer in it: these tests hold what a correct transform
does on real tissue (the metric falls on every plate, the transform does
not fold, the plates stay as near Allen's alignment as the affine fit left
them, and each is written as its section's deformation). Whether the bend
is anatomically right is judged by looking at the overlays.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
import torch

from langslice.engines import stackfit
from tests.allen_plates import allen_job, allen_positions, error_um, plates
from tests.registration_calls import elastix

pytestmark = pytest.mark.slow

PLATES = plates()
ALLEN_ANGLES = {"pitch": PLATES[0].pitch_deg, "yaw": PLATES[0].yaw_deg}


@dataclass(frozen=True)
class Fit:
    """The LDDMM fit these tests run and what it reaches on the plates.

    ``kernel_um`` is the width below which the transform does not bend,
    ``regularization`` the regularizer's weight beside the mean-squares
    metric, ``em_every`` how often the mixture weights are recomputed. The
    metric falls to under ``metric_left`` of what the affine fit left on
    the worst plate; the tissue moves ``moved_um`` at most (its median per
    plate), and no plate's median distance from Allen's alignment grows by
    more than ``drift_um``.
    """

    um_per_px: float = 50.0
    kernel_um: float = 500.0
    regularization: float = 1e-8
    steps: int = 150
    learning_rate: float = 4.0
    em_every: int = 10
    metric_left: float = 0.93
    moved_um: float = 200.0
    drift_um: float = 150.0


FIT = Fit()


@dataclass(frozen=True)
class Fitted:
    """One LDDMM fit of the plates: the metric before and after per plate,
    and each pixel's native position before and after."""

    before: torch.Tensor
    after: torch.Tensor
    linear: torch.Tensor
    native: torch.Tensor


@dataclass(frozen=True)
class Stack:
    """The plates after their affine fit, as the pieces read them."""

    job: Any
    sections: list[Any]
    images: stackfit.StackImages
    placement: stackfit.StackPlacement
    sampler: Any


@pytest.fixture(scope="module")
def stack() -> Iterator[Stack]:
    with allen_job(positions=allen_positions(), angles=ALLEN_ANGLES) as job:
        written = job.write(elastix(list(job.sections)))
        assert written.ok, written
        sections = sorted(job.sections, key=lambda section: section.id)
        yield Stack(
            job,
            sections,
            stackfit.StackImages.read(sections, um_per_px=FIT.um_per_px),
            stackfit.StackPlacement(sections),
            job.atlas.sampler(device="cpu", images=("nissl",)),
        )


def lddmm(stack: Stack, *, em: bool) -> Fitted:
    """Fit one velocity field per plate on the mean-squares metric, the
    atlas's Nissl image matched to each plate's intensity; with *em* the
    metric is weighted by the mixture's matching class."""
    images, placement = stack.images, stack.placement
    field = stackfit.VelocityField.per_section(placement, kernel_um=FIT.kernel_um)
    optimizer = torch.optim.Adam(field.parameters(), lr=FIT.learning_rate)
    linear = placement.native(images.fit_xy).detach()
    weight = images.tissue * images.valid
    matching = torch.ones_like(weight)
    metrics: list[torch.Tensor] = []
    for step in range(FIT.steps + 1):
        optimizer.zero_grad()
        native = field.native(linear)
        moving = stack.sampler(placement.points(images.fit_xy, native))["nissl"][:, None]
        matched = stackfit.losses.intensity_matched(moving, images.stain, weight)
        if em and step % FIT.em_every == 0:
            residual = matched - images.stain
            matching = stackfit.mixture_weights(residual, images.stain, images.valid).matching
        metrics.append(stackfit.losses.mean_squares(matched, images.stain, weight).detach())
        if step == FIT.steps:
            return Fitted(metrics[0], metrics[-1], linear, native.detach())
        metric = stackfit.losses.mean_squares(matched, images.stain, weight * matching)
        (metric + FIT.regularization * field.regularization()).sum().backward()
        optimizer.step()
    raise AssertionError("the loop returns at its last step")


def moved_um(stack: Stack, fitted: Fitted) -> list[float]:
    """Each plate's median displacement over its tissue, micrometres."""
    resolution = stack.placement.frame.resolution_um
    assert len(set(resolution)) == 1
    distance = (fitted.native - fitted.linear).norm(dim=-1) * resolution[0]
    tissue = (stack.images.tissue * stack.images.valid)[:, 0] > 0
    return [float(row[held].median()) for row, held in zip(distance, tissue, strict=True)]


@pytest.mark.parametrize("em", [False, True], ids=["plain", "em"])
def test_an_lddmm_fit_lowers_the_metric_on_every_plate_without_folding(
    stack: Stack, em: bool
) -> None:
    fitted = lddmm(stack, em=em)
    left = (fitted.after / fitted.before).tolist()
    assert max(left) < FIT.metric_left, left
    moved = moved_um(stack, fitted)
    assert 0.0 < min(moved) and max(moved) < FIT.moved_um, moved
    folded = stackfit.losses.folds(
        fitted.native, fitted.linear, shrink=0.0, grow=float("inf"), weight=stack.images.valid
    )
    assert folded.tolist() == [0.0] * len(PLATES)


def test_the_fitted_transform_is_written_as_each_section_s_deformation(stack: Stack) -> None:
    fitted = lddmm(stack, em=False)
    registrations = stackfit.warp_registrations(stack.sections, stack.images.rasters, fitted.native)
    for plate, section, registration in zip(PLATES, stack.sections, registrations, strict=True):
        assert section.id == plate.name and registration.deformation is not None
        affine = error_um(stack.job, plate)["median_um"]
        bent = error_um(stack.job, plate, registration)["median_um"]
        assert bent < affine + FIT.drift_um, (plate.name, affine, bent)
    written = stack.job.write(registrations)
    assert written.ok and all(row["status"] == "ok" for row in written.rows)


def test_one_transform_of_the_volume_carries_every_plate_and_reads_back_onto_its_plane(
    stack: Stack,
) -> None:
    images, placement = stack.images, stack.placement
    field = stackfit.VelocityField.whole_stack(placement, kernel_um=FIT.kernel_um)
    points = placement.points(images.fit_xy)
    native, off_plane = placement.in_plane(points)
    held = images.valid[:, 0] > 0
    unbent = (native - placement.native(images.fit_xy))[held].detach()
    assert float(unbent.abs().max()) < 1e-2
    assert float(off_plane[held].detach().abs().max()) < 0.05
    frame = placement.frame
    with torch.no_grad():
        field.whitened_velocity[0, :, frame.normal] = -30.0
        field.whitened_velocity[0, :, frame.col] = -100.0
    bent, lifted = placement.in_plane(field.transform_points(points))
    off = lifted[held].detach()
    along = (bent - native)[held].detach().norm(dim=-1) * frame.resolution_um[frame.col]
    assert 20.0 < float(off.min()) and float(off.max()) < 31.0
    assert 95.0 < float(along.min()) and float(along.max()) < 105.0
    carried = (along.square() + off.square()).sqrt().numpy()
    assert np.allclose(carried, float(np.hypot(30.0, 100.0)), atol=0.5)
