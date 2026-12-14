"""``stackfit``'s LDDMM pieces: a velocity warp is STalign's flow and kernel,
it bends without folding and a fit of it recovers a known bend, in a plane
and in the volume; the pixel sorting takes a missing piece out of a fit; the
brightness match is exact for a gain and an offset."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from langslice._vendor.stalign import _lddmm_common, _transforms
from langslice.engines import stackfit
from langslice.engines.stackfit.velocity import flow
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job


def _pixels(height: int, width: int) -> torch.Tensor:
    """``(1, H, W, 2)``: each pixel's ``(x, y)``."""
    y, x = torch.meshgrid(torch.arange(float(height)), torch.arange(float(width)), indexing="ij")
    return torch.stack([x, y], dim=-1)[None]


def _read(image: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """*image* ``(n, c, H, W)`` read at pixels *xy* ``(n, h, w, 2)``."""
    size = torch.tensor([image.shape[-1] - 1.0, image.shape[-2] - 1.0])
    return F.grid_sample(image, xy / size * 2.0 - 1.0, padding_mode="border", align_corners=True)


def _blobs(height: int, width: int) -> torch.Tensor:
    """``(1, 1, H, W)``: a smooth image with structure everywhere."""
    grid = _pixels(height, width)[0]
    x, y = grid[..., 0], grid[..., 1]
    waves = torch.sin(x / 5.0) * torch.cos(y / 7.0) + torch.sin((x + y) / 9.0)
    return (0.5 + 0.25 * waves)[None, None]


def test_a_velocity_warp_starts_flat_and_a_uniform_field_shifts_every_point() -> None:
    warp = stackfit.VelocityWarp((0.0, 0.0), (100.0, 80.0), kernel_um=20.0, fields=2)
    points = torch.rand(2, 7, 9, 2) * torch.tensor([100.0, 80.0])
    assert torch.equal(warp.moved(points), points)
    assert warp.energy().tolist() == [0.0, 0.0]
    with torch.no_grad():
        warp.momentum[0, :, 0] = 3.0
    shift = (warp.moved(points) - points).detach()
    assert torch.allclose(shift[0, ..., 0], torch.tensor(-3.0), atol=1e-4)
    assert torch.allclose(shift[0, ..., 1], torch.tensor(0.0), atol=1e-4)
    assert torch.equal(shift[1], torch.zeros_like(shift[1]))
    assert np.allclose(warp.energy().detach().numpy(), [9.0, 0.0], atol=1e-4)


def test_points_keep_their_units_and_one_field_takes_points_of_any_shape() -> None:
    warp = stackfit.VelocityWarp((0.0, 0.0), (10.0, 8.0), kernel_um=50.0, unit_um=25.0)
    with torch.no_grad():
        warp.momentum[0, :, 1] = 50.0
    points = torch.rand(3, 4, 5, 2) * torch.tensor([10.0, 8.0])
    shift = (warp.moved(points) - points).detach()
    assert torch.allclose(shift[..., 1], torch.tensor(-2.0), atol=1e-4)
    assert torch.allclose(shift[..., 0], torch.tensor(0.0), atol=1e-4)


def test_the_kernel_is_the_square_root_of_stalign_s() -> None:
    warp = stackfit.VelocityWarp(
        (0.0, 0.0), (88.0, 58.0), kernel_um=6.0, spacing_um=2.0, margin_um=0.0
    )
    nodes = [np.arange(0.0, 60.0, 2.0), np.arange(0.0, 90.0, 2.0)]
    _symbol, kernel, _cell = _lddmm_common.kernels(nodes, 6.0, 2.0)
    assert tuple(warp.momentum.shape[-2:]) == kernel.shape
    ours = warp.root_kernel.double().numpy() ** 2
    assert np.allclose(ours, kernel[:, : ours.shape[1]], rtol=1e-4, atol=1e-9)


def test_the_flow_is_stalign_s_position_field() -> None:
    torch.manual_seed(0)
    nodes = [np.arange(0.0, 60.0, 2.0), np.arange(0.0, 90.0, 2.0)]
    _symbol, kernel, _cell = _lddmm_common.kernels(nodes, 6.0, 2.0)
    rough = torch.randn(4, 30, 45, 2, dtype=torch.float64) * 40.0
    spectrum = torch.fft.fftn(rough, dim=(1, 2)) * torch.as_tensor(kernel)[None, ..., None] ** 0.5
    velocity = torch.fft.ifftn(spectrum, dim=(1, 2)).real
    theirs = _transforms.v_to_phii(nodes, velocity)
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


def test_a_fit_of_the_velocities_recovers_a_known_bend_without_folding() -> None:
    height, width = 64, 80
    atlas = _blobs(height, width)
    pixels = _pixels(height, width)
    x, y = pixels[..., 0], pixels[..., 1]
    bend = torch.stack(
        [3.0 * torch.sin(y / height * 3.14159), -2.5 * torch.sin(x / width * 3.14159)], dim=-1
    )
    section = _read(atlas, pixels + bend)
    weight = torch.ones_like(section)
    warp = stackfit.VelocityWarp((0.0, 0.0), (width - 1.0, height - 1.0), kernel_um=8.0)
    optimizer = torch.optim.Adam(warp.parameters(), lr=0.5)
    before = float(stackfit.losses.mismatch(atlas, section, weight)[0])
    for _ in range(150):
        optimizer.zero_grad()
        predicted = _read(atlas, warp.moved(pixels))
        loss = stackfit.losses.mismatch(predicted, section, weight) + 1e-5 * warp.energy()
        loss.sum().backward()
        optimizer.step()
    moved = warp.moved(pixels).detach()
    after = float(stackfit.losses.mismatch(_read(atlas, moved), section, weight)[0])
    assert after < 0.05 * before
    inner = (slice(None), slice(8, -8), slice(8, -8))
    assert float((moved - pixels - bend)[inner].norm(dim=-1).mean()) < 0.5
    assert float(stackfit.losses.folds(moved, pixels)[0]) == 0.0


def _smallest_area(xy: torch.Tensor) -> float:
    """The smallest signed area a pixel of the map *xy* keeps (below 0: a fold)."""
    across = xy[:, :-1, 1:] - xy[:, :-1, :-1]
    down = xy[:, 1:, :-1] - xy[:, :-1, :-1]
    return float((across[..., 0] * down[..., 1] - across[..., 1] * down[..., 0]).min())


def test_a_bend_that_folds_in_one_step_does_not_fold_as_a_flow() -> None:
    torch.manual_seed(1)
    flowed = stackfit.VelocityWarp((0.0, 0.0), (63.0, 63.0), kernel_um=8.0, steps=12)
    at_once = stackfit.VelocityWarp((0.0, 0.0), (63.0, 63.0), kernel_um=8.0, steps=1)
    with torch.no_grad():
        at_once.momentum.normal_(0.0, 100.0)
        flowed.momentum[:] = at_once.momentum
    pixels = _pixels(64, 64)
    moved = flowed.moved(pixels).detach()
    assert float((moved - pixels).norm(dim=-1).max()) > 16.0
    assert _smallest_area(moved) > 0.1
    assert _smallest_area(at_once.moved(pixels).detach()) < 0.0


def test_the_pixel_sorting_takes_a_missing_piece_out_of_the_match() -> None:
    atlas = _blobs(48, 48)
    section = atlas.clone()
    section[..., 12:28, 12:28] = 0.0
    section[..., :3, :] = 0.0
    section[..., -3:, :] = 0.0
    section[..., :, :3] = 0.0
    section[..., :, -3:] = 0.0
    observed = torch.ones_like(section)
    sorting = stackfit.sort_pixels(atlas - section, section, observed)
    assert float(stackfit.border_brightness(section, observed)[0, 0]) == 0.0
    assert float(sorting.match[..., 14:26, 14:26].max()) < 0.05
    assert float(sorting.background[..., 14:26, 14:26].min()) > 0.95
    assert float(sorting.match[..., 30:44, 30:44].min()) > 0.95
    assert float(sorting.artifact.max()) == 0.0
    total = sorting.match + sorting.background + sorting.artifact
    assert torch.allclose(total, torch.ones_like(total), atol=1e-5)
    plain = float(stackfit.losses.mismatch(atlas, section, observed)[0])
    sorted_out = float(stackfit.losses.mismatch(atlas, section, observed * sorting.match)[0])
    assert plain > 0.02 and sorted_out < 1e-4


def test_an_artifact_brightness_adds_the_third_class() -> None:
    atlas = _blobs(48, 48)
    section = atlas.clone()
    section[..., 5:15, 5:15] = 0.0
    section[..., 30:40, 30:40] = 3.0
    observed = torch.ones_like(section)
    sorting = stackfit.sort_pixels(atlas - section, section, observed, background=0.0, artifact=3.0)
    assert float(sorting.artifact[..., 32:38, 32:38].min()) > 0.95
    assert float(sorting.background[..., 7:13, 7:13].min()) > 0.95
    assert float(sorting.match[..., 18:28, 18:28].min()) > 0.95


def test_the_brightness_match_is_exact_for_a_gain_and_an_offset() -> None:
    atlas = _blobs(32, 40).repeat(2, 1, 1, 1)
    section = torch.cat([2.0 * atlas[:1] + 0.3, 0.1 - 0.5 * atlas[1:]])
    weight = torch.ones_like(section)
    matched = stackfit.losses.brightness_matched(atlas, section, weight)
    assert torch.allclose(matched, section, atol=1e-3)
    assert float(stackfit.losses.mismatch(matched, section, weight).max()) < 1e-6
    curved = atlas.square() + 0.2
    assert (
        float(
            stackfit.losses.mismatch(
                stackfit.losses.brightness_matched(atlas, curved, weight, order=2), curved, weight
            ).max()
        )
        < 1e-6
    )


@pytest.mark.slow
def test_a_section_s_warp_is_proposed_as_its_deformation() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        placement = stackfit.StackPlacement(sections)
        warp = stackfit.VelocityWarp.per_section(placement, kernel_um=500.0)
        linear = placement.native(images.fit_xy)
        assert torch.equal(warp.native(linear), linear)
        with torch.no_grad():
            warp.momentum[0, :, 0] = -100.0
        bent = warp.native(linear).detach()
        moved = (bent - linear.detach()).numpy()
        assert np.allclose(moved[0, ..., 0], 2.0, atol=1e-3)
        assert np.allclose(moved[0, ..., 1], 0.0, atol=1e-3)
        assert np.allclose(moved[1:], 0.0)
        flat = stackfit.warp_proposals(sections, images.rasters, linear.detach())
        made = stackfit.warp_proposals(sections, images.rasters, bent)
        assert made[0].deformation is not None
        shifts = [
            np.asarray(after.map) - np.asarray(before.map)
            for before, after in zip(flat, made, strict=True)
        ]
        assert float(np.abs(shifts[0]).max()) > 0.0
        assert float(np.abs(shifts[1]).max()) == 0.0


def test_one_warp_of_the_volume_bends_every_section_and_reads_back_onto_its_plane() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        sections = job.sections
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        placement = stackfit.StackPlacement(sections)
        warp = stackfit.VelocityWarp.whole_stack(placement, kernel_um=500.0)
        points = placement.points(images.fit_xy)
        native, off = placement.in_plane(points)
        assert torch.allclose(native, placement.native(images.fit_xy), atol=1e-3)
        assert float(off.detach().abs().max()) < 0.01
        frame = placement.frame
        with torch.no_grad():
            warp.momentum[0, :, frame.normal] = -30.0
            warp.momentum[0, :, frame.col] = -100.0
        carried = warp.moved(points)
        bent, lifted = placement.in_plane(carried)
        assert torch.allclose(lifted, torch.tensor(30.0), atol=0.05)
        shift = (bent - native).detach()
        assert torch.allclose(shift[..., 0], torch.tensor(2.0), atol=1e-2)
        assert torch.allclose(shift[..., 1], torch.tensor(0.0), atol=1e-2)


@pytest.mark.slow
def test_an_lddmm_fit_from_the_pieces_brings_a_shifted_atlas_back_onto_its_sections() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        placement = stackfit.StackPlacement(sections)
        with torch.no_grad():
            placement.shift += torch.tensor([2.0, -1.5])
        linear = placement.native(images.fit_xy).detach()
        weight = images.tissue * images.valid
        match = torch.ones_like(weight)
        warp = stackfit.VelocityWarp.per_section(placement, kernel_um=500.0)
        optimizer = torch.optim.Adam(warp.parameters(), lr=4.0)
        missed: list[float] = []
        native = linear
        for step in range(120):
            optimizer.zero_grad()
            native = warp.native(linear)
            atlas = sampler(placement.points(images.fit_xy, native))["template"][:, None]
            predicted = stackfit.losses.brightness_matched(atlas, images.stain, weight)
            if step % 10 == 0:
                residual = predicted - images.stain
                match = stackfit.sort_pixels(residual, images.stain, images.valid).match
            loss = stackfit.losses.mismatch(predicted, images.stain, weight * match)
            missed.append(float(loss.detach().max()))
            (loss + 1e-9 * warp.energy()).sum().backward()
            optimizer.step()
        assert missed[-1] < 0.2 * missed[0]
        assert float(stackfit.losses.folds(native.detach(), linear).max()) == 0.0
        written = job.write(stackfit.warp_proposals(sections, images.rasters, native.detach()))
        assert written.ok and all(row["status"] == "ok" for row in written.rows)
