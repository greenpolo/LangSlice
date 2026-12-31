"""``stackfit``'s LDDMM pieces: a velocity field is STalign's flow and kernel
(as recorded in ``tests/vendored.py``), its points split into interleaved sets on
the GPU move and differentiate as when whole, one made on a thread leaves a CUDA
graph another thread captures, it bends without folding, and a fit
of it recovers a known bend of a real Nissl plate; the mixture weights take
a missing piece of the plate out of a fit; the intensity match is exact for
a gain and an offset. The fits on the plates against the atlas are in ``tests/real``."""

from __future__ import annotations

import threading
from dataclasses import replace
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from langslice.engines import stackfit
from langslice.engines.graphs import GRAPHING, run_steps
from langslice.engines.stackfit import velocity as velocity_module
from langslice.engines.stackfit.mixture import border_intensity
from langslice.engines.stackfit.velocity import flow
from tests.allen_plates import FOLDER
from tests.vendored import recorded

PLATE = "s226.jpg"
TISSUE_BRIGHTNESS = 0.06
MISSING = (..., slice(40, 70), slice(50, 80))
ARTIFACT = (..., slice(80, 95), slice(95, 115))


def _pixels(height: int, width: int) -> torch.Tensor:
    """``(1, H, W, 2)``: each pixel's ``(x, y)``."""
    y, x = torch.meshgrid(torch.arange(float(height)), torch.arange(float(width)), indexing="ij")
    return torch.stack([x, y], dim=-1)[None]


def _read(image: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """*image* ``(n, c, H, W)`` read at pixels *xy* ``(n, h, w, 2)``."""
    size = torch.tensor([image.shape[-1] - 1.0, image.shape[-2] - 1.0])
    return F.grid_sample(image, xy / size * 2.0 - 1.0, padding_mode="border", align_corners=True)


def _plate(height: int, width: int) -> torch.Tensor:
    """``(1, 1, H, W)``: a real Nissl plate of the Allen Reference Atlas
    (``tests/data/allen``), its stain as brightness on a dark slide."""
    grey = Image.open(FOLDER / PLATE).convert("L").resize((width, height), Image.Resampling.BOX)
    return torch.from_numpy(1.0 - np.asarray(grey, dtype=np.float32) / 255.0)[None, None]


def test_a_velocity_field_starts_as_the_identity_and_a_uniform_field_shifts_every_point() -> None:
    field = stackfit.VelocityField((0.0, 0.0), (100.0, 80.0), kernel_um=20.0, fields=2)
    points = torch.rand(2, 7, 9, 2) * torch.tensor([100.0, 80.0])
    assert torch.equal(field.transform_points(points), points)
    assert field.regularization().tolist() == [0.0, 0.0]
    with torch.no_grad():
        field.whitened_velocity[0, :, 0] = 3.0
    shift = (field.transform_points(points) - points).detach()
    assert torch.allclose(shift[0, ..., 0], torch.tensor(-3.0), atol=1e-4)
    assert torch.allclose(shift[0, ..., 1], torch.tensor(0.0), atol=1e-4)
    assert torch.equal(shift[1], torch.zeros_like(shift[1]))
    assert np.allclose(field.regularization().detach().numpy(), [9.0, 0.0], atol=1e-4)


def test_points_keep_their_units_and_one_field_takes_points_of_any_shape() -> None:
    field = stackfit.VelocityField((0.0, 0.0), (10.0, 8.0), kernel_um=50.0, unit_um=25.0)
    with torch.no_grad():
        field.whitened_velocity[0, :, 1] = 50.0
    points = torch.rand(3, 4, 5, 2) * torch.tensor([10.0, 8.0])
    shift = (field.transform_points(points) - points).detach()
    assert torch.allclose(shift[..., 1], torch.tensor(-2.0), atol=1e-4)
    assert torch.allclose(shift[..., 0], torch.tensor(0.0), atol=1e-4)


def test_the_kernel_is_the_square_root_of_stalign_s() -> None:
    field = stackfit.VelocityField(
        (0.0, 0.0), (88.0, 58.0), kernel_um=6.0, spacing_um=2.0, margin_um=0.0
    )
    kernel = recorded("stalign_flow")["kernel"]
    assert tuple(field.whitened_velocity.shape[-2:]) == kernel.shape
    ours = field.root_kernel.double().numpy() ** 2
    assert np.allclose(ours, kernel[:, : ours.shape[1]], rtol=1e-4, atol=1e-9)


def test_the_flow_is_stalign_s_position_field() -> None:
    case = recorded("stalign_flow")
    velocity = torch.as_tensor(case["velocity"])
    theirs = torch.as_tensor(case["position"])
    nodes = [case["rows_um"], case["cols_um"]]
    start = torch.stack(torch.meshgrid(*[torch.as_tensor(axis) for axis in nodes], indexing="ij"))
    assert float((theirs - start).abs().max()) > 2.0
    points = start.flip(0).permute(1, 2, 0).reshape(1, -1, 2)
    ours = flow(
        points,
        velocity.permute(0, 3, 1, 2).flip(1)[None],
        torch.tensor([0.0, 0.0], dtype=torch.float64),
        torch.tensor([88.0, 58.0], dtype=torch.float64),
    )
    held = ours.reshape(30, 45, 2).permute(2, 0, 1).flip(0)
    inner = (slice(None), slice(5, -5), slice(5, -5))
    assert float((held - theirs)[inner].abs().max()) < 0.05


DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
def test_the_flow_split_into_interleaved_sets_moves_and_differentiates_as_one(
    device: str,
) -> None:
    generator = torch.Generator().manual_seed(0)
    velocity = (torch.randn(1, 5, 2, 20, 30, generator=generator, dtype=torch.float64) * 3).to(
        device
    )
    box = torch.tensor([290.0, 190.0], dtype=torch.float64)
    points = (torch.rand(1, 70001, 2, generator=generator, dtype=torch.float64) * box).to(device)
    pull = torch.randn(1, 70001, 2, generator=generator, dtype=torch.float64).to(device)
    low, high = torch.zeros(2, dtype=torch.float64).to(device), box.to(device)

    def moved_and_gradients() -> tuple[torch.Tensor, ...]:
        held_points = points.clone().requires_grad_(True)
        held_velocity = velocity.clone().requires_grad_(True)
        moved = flow(held_points, held_velocity, low, high)
        return (moved.detach(), *torch.autograd.grad(moved, (held_points, held_velocity), pull))

    with mock.patch.object(torch, "get_num_threads", return_value=4):
        split = moved_and_gradients()
    whole_flow = replace(velocity_module.FLOW, stripe_points=1 << 30)
    with mock.patch.object(velocity_module, "FLOW", whole_flow):
        whole = moved_and_gradients()
    assert torch.equal(split[0], whole[0])
    for ours, theirs in zip(split, whole, strict=True):
        assert float((ours - theirs).abs().max()) < 1e-12


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dims", [2, 3])
def test_a_read_split_over_threads_reads_and_differentiates_as_one(device: str, dims: int) -> None:
    generator = torch.Generator().manual_seed(1)
    grid = (3, 40, 50) if dims == 2 else (3, 9, 40, 50)
    shape = (300, 251) if dims == 2 else (1, 300, 251)
    image = torch.randn(1, *grid, generator=generator, dtype=torch.float64).to(device)
    unit = (torch.rand(1, *shape, dims, generator=generator, dtype=torch.float64) * 2.2 - 1.1).to(
        device
    )
    pull = torch.randn(1, 3, *shape, generator=generator, dtype=torch.float64).to(device)

    def read_and_gradients() -> tuple[torch.Tensor, ...]:
        held_image = image.clone().requires_grad_(True)
        held_unit = unit.clone().requires_grad_(True)
        read = velocity_module.bilinear_read(held_image, held_unit)
        return (read.detach(), *torch.autograd.grad(read, (held_image, held_unit), pull))

    with mock.patch.object(torch, "get_num_threads", return_value=7):
        split = read_and_gradients()
    plain = F.grid_sample(image, unit, mode="bilinear", padding_mode="border", align_corners=True)
    assert torch.equal(split[0], plain)
    with mock.patch.object(torch, "get_num_threads", return_value=1):
        whole = read_and_gradients()
    assert torch.equal(split[0], whole[0])
    assert torch.equal(split[2], whole[2])
    assert float((split[1] - whole[1]).abs().max()) < 1e-10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_velocity_field_made_while_another_thread_captures_a_graph_loses_neither() -> None:
    device = torch.device("cuda")
    lost: list[RuntimeError] = []
    captured = threading.Event()

    def stepped(field: stackfit.VelocityField) -> None:
        torch.autograd.grad(field.velocity().square().sum(), field.whitened_velocity)

    def capture() -> None:
        field = stackfit.VelocityField((0.0, 0.0), (630.0, 950.0), kernel_um=20.0, device=device)

        def step() -> None:
            for _ in range(10):
                stepped(field)

        try:
            for _ in range(40):
                run_steps(step, GRAPHING.warmup_steps + 2, device, True, lambda k: None)
        except RuntimeError as error:
            lost.append(error)
        finally:
            captured.set()

    def make() -> None:
        made = 0
        try:
            while not captured.is_set():
                made += 1
                high = (300.0 + 10.0 * (made % 150), 400.0 + 10.0 * (made * 7 % 170))
                stepped(stackfit.VelocityField((0.0, 0.0), high, kernel_um=20.0, device=device))
        except RuntimeError as error:
            lost.append(error)
        assert made > 1

    threads = [threading.Thread(target=capture), threading.Thread(target=make)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not lost


def test_a_fit_of_the_velocities_recovers_a_known_bend_of_a_real_plate_without_folding() -> None:
    height, width = 118, 160
    moving = _plate(height, width)
    pixels = _pixels(height, width)
    x, y = pixels[..., 0], pixels[..., 1]
    bend = torch.stack(
        [5.0 * torch.sin(y / height * 3.14159), -4.0 * torch.sin(x / width * 3.14159)], dim=-1
    )
    fixed = _read(moving, pixels + bend)
    weight = torch.ones_like(fixed)
    field = stackfit.VelocityField((0.0, 0.0), (width - 1.0, height - 1.0), kernel_um=16.0)
    optimizer = torch.optim.Adam(field.parameters(), lr=1.0)
    before = float(stackfit.losses.mean_squares(moving, fixed, weight)[0])
    for _ in range(200):
        optimizer.zero_grad()
        resampled = _read(moving, field.transform_points(pixels))
        loss = (
            stackfit.losses.mean_squares(resampled, fixed, weight) + 1e-6 * field.regularization()
        )
        loss.sum().backward()
        optimizer.step()
    found = field.transform_points(pixels).detach()
    after = float(stackfit.losses.mean_squares(_read(moving, found), fixed, weight)[0])
    assert after < 0.01 * before
    tissue = fixed[0, 0] > TISSUE_BRIGHTNESS
    missed = (found - pixels - bend)[0].norm(dim=-1)
    assert float(bend[0].norm(dim=-1)[tissue].mean()) > 4.0
    assert float(missed[tissue].mean()) < 0.2
    assert float(stackfit.losses.folds(found, pixels)[0]) == 0.0


def _smallest_area(xy: torch.Tensor) -> float:
    """The smallest signed area a pixel of the map *xy* keeps (below 0: a fold)."""
    across = xy[:, :-1, 1:] - xy[:, :-1, :-1]
    down = xy[:, 1:, :-1] - xy[:, :-1, :-1]
    return float((across[..., 0] * down[..., 1] - across[..., 1] * down[..., 0]).min())


def test_a_bend_that_folds_in_one_step_does_not_fold_as_a_flow() -> None:
    torch.manual_seed(1)
    flowed = stackfit.VelocityField((0.0, 0.0), (63.0, 63.0), kernel_um=8.0, steps=12)
    at_once = stackfit.VelocityField((0.0, 0.0), (63.0, 63.0), kernel_um=8.0, steps=1)
    with torch.no_grad():
        at_once.whitened_velocity.normal_(0.0, 100.0)
        flowed.whitened_velocity[:] = at_once.whitened_velocity
    pixels = _pixels(64, 64)
    found = flowed.transform_points(pixels).detach()
    assert float((found - pixels).norm(dim=-1).max()) > 16.0
    assert _smallest_area(found) > 0.1
    assert _smallest_area(at_once.transform_points(pixels).detach()) < 0.0


def test_the_mixture_weights_take_a_missing_piece_of_a_real_plate_out_of_the_metric() -> None:
    moving = _plate(118, 160)
    fixed = moving.clone()
    slide = float(border_intensity(fixed, torch.ones_like(fixed))[0, 0])
    assert 0.0 < slide < TISSUE_BRIGHTNESS
    fixed[MISSING] = slide
    observed = torch.ones_like(fixed)
    weights = stackfit.mixture_weights(moving - fixed, fixed, observed)
    lost = (moving > TISSUE_BRIGHTNESS)[MISSING]
    assert int(lost.sum()) > 500
    assert float(weights.matching[MISSING][lost].mean()) < 0.1
    assert float(weights.background[MISSING][lost].mean()) > 0.9
    kept = torch.ones_like(fixed, dtype=torch.bool)
    kept[MISSING] = False
    assert float(weights.matching[kept].min()) > 0.9
    assert float(weights.artifact.max()) == 0.0
    total = weights.matching + weights.background + weights.artifact
    assert torch.allclose(total, torch.ones_like(total), atol=1e-5)
    every_pixel = float(stackfit.losses.mean_squares(moving, fixed, observed)[0])
    weighted = float(stackfit.losses.mean_squares(moving, fixed, observed * weights.matching)[0])
    assert weighted < 0.02 * every_pixel


def test_an_artifact_intensity_adds_the_third_class() -> None:
    moving = _plate(118, 160)
    fixed = moving.clone()
    fixed[ARTIFACT] = 3.0
    fixed[MISSING] = 0.0
    observed = torch.ones_like(fixed)
    weights = stackfit.mixture_weights(
        moving - fixed, fixed, observed, background=0.0, artifact=3.0
    )
    lost = (moving > TISSUE_BRIGHTNESS)[MISSING]
    assert float(weights.artifact[ARTIFACT].min()) > 0.95
    assert float(weights.background[MISSING][lost].mean()) > 0.9
    kept = torch.ones_like(fixed, dtype=torch.bool)
    kept[MISSING] = False
    kept[ARTIFACT] = False
    assert float(weights.matching[kept].min()) > 0.9


def test_the_intensity_match_is_exact_for_a_gain_and_an_offset() -> None:
    moving = _plate(59, 80).repeat(2, 1, 1, 1)
    fixed = torch.cat([2.0 * moving[:1] + 0.3, 0.1 - 0.5 * moving[1:]])
    weight = torch.ones_like(fixed)
    matched = stackfit.losses.intensity_matched(moving, fixed, weight)
    assert torch.allclose(matched, fixed, atol=1e-3)
    assert float(stackfit.losses.mean_squares(matched, fixed, weight).max()) < 1e-6
    curved = moving.square() + 0.2
    assert (
        float(
            stackfit.losses.mean_squares(
                stackfit.losses.intensity_matched(moving, curved, weight, order=2), curved, weight
            ).max()
        )
        < 1e-6
    )
