"""``langslice.engines.stackfit``: the stack as torch parameters agrees with the job's
own geometry, its gradients reach the placement, its result writes back
exactly, and a fit built from its pieces finds a section moved off its place."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from langslice.core.atlas import sampler as sampler_module
from langslice.core.atlas.sampler import AtlasSampler
from langslice.engines import stackfit
from langslice.engines.stackfit.geometry import PlaneFrame, plane_to_um
from tests.slab_job import POSITIONS, fit_affine, slab_job


@pytest.mark.parametrize(
    ("position", "pitch", "yaw"), [(0.1, 0.0, 0.0), (0.15, 4.0, -3.0), (0.2, -7.5, 2.5)]
)
def test_the_torch_plane_is_the_jobs_plane(position: float, pitch: float, yaw: float) -> None:
    with slab_job(positions=POSITIONS) as job:
        planes = job.atlas.planes(position, pitch_deg=pitch, yaw_deg=yaw)
        frame = PlaneFrame.of(planes.atlas, planes.plane)
        made = plane_to_um(
            frame,
            torch.tensor(position, dtype=torch.float64),
            torch.tensor(pitch, dtype=torch.float64),
            torch.tensor(yaw, dtype=torch.float64),
        )
        assert np.allclose(made.numpy(), planes.pixel_to_um(), atol=1e-6)


@pytest.mark.slow
def test_the_placement_starts_where_the_job_holds_the_sections() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        model = stackfit.StackPlacement(sections)
        assert np.allclose(model.positions_mm.detach().numpy(), list(POSITIONS.values()), atol=1e-6)
        fit_xy = torch.tensor([[[10.0, 12.0], [40.0, 30.0]]] * len(sections))
        points = model.points(fit_xy).detach().numpy()
        for section, held in zip(sections, points, strict=True):
            expected = section.to_atlas_um(fit_xy[0].numpy(), grid="fixed")
            assert np.allclose(held, expected, atol=0.5)


@pytest.mark.slow
def test_gradients_reach_every_part_of_the_placement() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        model = stackfit.StackPlacement(job.sections)
        model.angles_deg.data += 1.0
        width, height = job.sections[0].fixed_size
        fit_xy = torch.rand(len(POSITIONS), 12, 12, 2) * torch.tensor([width, height])
        sampler(model.points(fit_xy))["template"].sum().backward()
        for part in (model.offset_mm, model.angles_deg, model.matrix, model.shift):
            assert part.grad is not None and torch.isfinite(part.grad).all()
            assert float(part.grad.abs().sum()) > 0.0


def test_the_sampler_reads_what_the_plane_samples() -> None:
    with slab_job(positions=POSITIONS) as job:
        sampler = job.atlas.sampler(device="cpu", regions=["STR"])
        plane = job.atlas.planes(0.15)
        y, x = np.mgrid[20:100:7, 20:140:9]
        xy = np.stack([x, y], axis=-1).astype(np.float64)
        points = torch.as_tensor(plane.points_um(xy), dtype=torch.float32)
        assert np.array_equal(sampler.labels(points).numpy(), plane.sample("annotation", xy=xy))
        read = sampler(points)
        inside_striatum = np.isin(plane.sample("annotation", xy=xy), job.atlas.regions("STR").ids)
        assert inside_striatum.any()
        assert np.allclose(read.distance("STR").numpy()[inside_striatum], 0.0, atol=1e-3)
        assert (read.distance("STR").numpy()[~inside_striatum] > 0).all()


@pytest.mark.parametrize("um", [None, 100.0, 150.0])
def test_a_sampler_built_in_thin_slabs_holds_what_one_built_whole_holds(
    monkeypatch: pytest.MonkeyPatch, um: float | None
) -> None:
    with slab_job(positions=POSITIONS) as job:
        plane = job.atlas.planes(0.15, pitch_deg=6.0, yaw_deg=-4.0)
        y, x = np.mgrid[0:160:3, 0:228:3]
        xy = np.stack([x, y], axis=-1).astype(np.float64)
        points = torch.as_tensor(plane.points_um(xy), dtype=torch.float32)

        def build(slab_voxels: int) -> AtlasSampler:
            sampling = replace(sampler_module.SAMPLING, slab_voxels=slab_voxels)
            monkeypatch.setattr(sampler_module, "SAMPLING", sampling)
            return job.atlas.sampler(
                device="cpu",
                images=("template",),
                regions=["STR"],
                classes=job.atlas.regions(["STR", "TH"]),
                exclude="TH",
                um=um,
            )

        whole, thin = build(1 << 40), build(1)
        assert whole.shape == thin.shape
        read, again = whole(points), thin(points)
        assert read.classes is not None and again.classes is not None
        assert float(read.inside.max()) > 0.9 and float(read["template"].max()) > 0.1
        assert torch.equal(read["template"], again["template"])
        assert torch.equal(read.inside, again.inside)
        assert torch.equal(read.classes, again.classes)
        assert torch.equal(read.distance("STR"), again.distance("STR"))
        assert torch.equal(whole.labels(points), thin.labels(points))


@pytest.mark.slow
def test_a_written_fit_puts_the_sections_where_the_model_has_them() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        model = stackfit.StackPlacement(job.sections)
        with torch.no_grad():
            model.offset_mm += torch.tensor([0.01, -0.02, 0.0])
            model.shift += torch.tensor([3.0, -2.0])
        result = job.write(model.registrations(), angles=model.angles)
        assert result.ok and sorted(result.written) == sorted(POSITIONS)
        for section, position, linear in zip(
            job.sections,
            model.positions_mm.detach().numpy(),
            model.linear.detach().numpy(),
            strict=True,
        ):
            assert section.position_mm == pytest.approx(float(position), abs=1e-4)
            assert np.allclose(section.fixed_to_moving, linear, atol=1e-3)


@pytest.mark.slow
def test_a_fit_from_the_pieces_brings_a_moved_section_back() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        model = stackfit.StackPlacement(sections)
        truth = model.shift.detach().clone()
        with torch.no_grad():
            model.shift[0] += torch.tensor([6.0, -4.0])
        start = float((model.shift[0] - truth[0]).norm())
        optimizer = torch.optim.Adam(
            [{"params": [model.shift], "lr": 0.3}, {"params": [model.matrix], "lr": 0.002}]
        )
        for _ in range(250):
            optimizer.zero_grad()
            read = sampler(model.points(images.fit_xy))
            atlas = read["template"][:, None]
            loss = -stackfit.losses.correlation(
                images.stain, atlas, images.tissue, blurs=(1, 3, 9)
            ).mean()
            loss.backward()
            optimizer.step()
        end = float((model.shift[0] - truth[0]).norm())
        assert start > 7.0 and end < 1.0


def test_folds_cost_nothing_for_a_smooth_map_and_most_where_it_folds() -> None:
    y, x = torch.meshgrid(torch.arange(8.0), torch.arange(8.0), indexing="ij")
    start = torch.stack([x, y], dim=-1)[None]
    assert float(stackfit.losses.folds(start * 1.2, start)[0]) == 0.0
    folded = start.clone()
    folded[0, :, 4:, 0] = 8.0 - folded[0, :, 4:, 0]
    assert float(stackfit.losses.folds(folded, start)[0]) > 0.1
    mirrored = start * torch.tensor([-1.0, 1.0])
    assert float(stackfit.losses.folds(mirrored * 1.2, mirrored)[0]) == 0.0
    assert float(stackfit.losses.folds(folded * torch.tensor([-1.0, 1.0]), mirrored)[0]) > 0.1
    padded = start.clone()
    padded[0, 6:] = 0.0
    padded[0, :, 6:] = 0.0
    held = torch.zeros(1, 1, 8, 8)
    held[..., :6, :6] = 1.0
    assert float(stackfit.losses.folds(padded, padded, weight=held)[0]) == 0.0


@pytest.mark.slow
def test_a_warp_field_starts_flat_and_its_registration_is_the_map_it_bends() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        model = stackfit.StackPlacement(sections)
        warp = stackfit.WarpField(len(sections), (4, 4))
        linear = model.native(images.fit_xy)
        assert torch.equal(warp.native(linear), linear)
        with torch.no_grad():
            warp.grid[0, 0] += 0.5
        bent = warp.native(linear).detach()
        moved = (bent - linear.detach()).numpy()
        assert np.allclose(moved[0, ..., 0], 0.5, atol=1e-5)
        assert np.allclose(moved[0, ..., 1], 0.0) and np.allclose(moved[1:], 0.0)
        assert float(warp.smoothness().detach()[0]) == 0.0
        with torch.no_grad():
            warp.grid[1, 1, 1, 1] += 2.0
        smooth = warp.smoothness().detach()
        assert float(smooth[1]) > 0.5 and float(smooth[2]) == 0.0
        flat = stackfit.warp_registrations(sections, images.rasters, linear.detach())
        made = stackfit.warp_registrations(sections, images.rasters, warp.native(linear).detach())
        assert len(made) == len(sections)
        shifts = [
            np.asarray(after.map) - np.asarray(before.map)
            for before, after in zip(flat, made, strict=True)
        ]
        assert made[0].deformation is not None
        assert np.median(shifts[0][..., 0]) == pytest.approx(0.5, abs=0.05)
        assert np.abs(shifts[0][..., 1]).max() < 0.05
        assert np.abs(shifts[1][..., 0]).max() < 1e-3 and np.abs(shifts[1][..., 1]).max() > 1.0
        assert np.abs(shifts[2]).max() < 1e-3


def test_planes_exclude_reads_regions_as_outside() -> None:
    with slab_job(positions=POSITIONS) as job:
        plane = job.atlas.planes(1.0)
        y, x = np.mgrid[10:150:5, 10:220:5]
        xy = np.stack([x, y], axis=-1).astype(np.float64)
        points = torch.as_tensor(plane.points_um(xy), dtype=torch.float32)
        whole = job.atlas.sampler(device="cpu")
        without = job.atlas.sampler(device="cpu", exclude="STR")
        none = job.atlas.sampler(device="cpu", exclude=())
        in_str = np.isin(plane.sample("annotation", xy=xy), job.atlas.regions("STR").ids)
        assert in_str.any() and (~in_str).any()
        seen, left = whole(points), without(points)
        assert float(seen.inside.numpy()[in_str].mean()) > 0.9
        assert float(left.inside.numpy()[in_str].mean()) < 0.1
        assert float(left["template"].numpy()[in_str].max()) < 0.1 * float(seen["template"].max())
        assert np.allclose(none(points).inside.numpy(), seen.inside.numpy())
        far = ~np.isin(
            plane.sample("annotation", xy=xy),
            job.atlas.regions("STR").merged().ids,
        )
        assert np.allclose(
            left["template"].numpy()[far][::50], seen["template"].numpy()[far][::50], atol=0.2
        )
