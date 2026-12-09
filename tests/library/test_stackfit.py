"""``langslice.engines.stackfit``: the stack as torch parameters agrees with the job's
own geometry, its gradients reach the placement, its result writes back
exactly, and a fit built from its pieces finds a section moved off its place."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from langslice.engines import stackfit
from tests.synthetic_job import POSITIONS, synthetic_job


@pytest.mark.parametrize(
    ("position", "pitch", "yaw"), [(0.1, 0.0, 0.0), (0.15, 4.0, -3.0), (0.2, -7.5, 2.5)]
)
def test_the_torch_plane_is_the_jobs_plane(position: float, pitch: float, yaw: float) -> None:
    with synthetic_job(positions=POSITIONS) as job:
        planes = job.atlas.planes(position, pitch_deg=pitch, yaw_deg=yaw)
        frame = stackfit.PlaneFrame.of(planes.atlas, planes.plane)
        made = stackfit.plane_to_um(
            frame,
            torch.tensor(position, dtype=torch.float64),
            torch.tensor(pitch, dtype=torch.float64),
            torch.tensor(yaw, dtype=torch.float64),
        )
        assert np.allclose(made.numpy(), planes.pixel_to_um(), atol=1e-6)


def test_the_placement_starts_where_the_job_holds_the_sections() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=list(POSITIONS))["status"] == "ok"
        sections = job.sections
        model = stackfit.StackPlacement(sections)
        assert np.allclose(model.positions_mm.detach().numpy(), list(POSITIONS.values()), atol=1e-6)
        fit_xy = torch.tensor([[[10.0, 12.0], [40.0, 30.0]]] * len(sections))
        points = model.points(fit_xy).detach().numpy()
        for section, held in zip(sections, points, strict=True):
            expected = section.to_atlas_um(fit_xy[0].numpy(), grid="fit")
            assert np.allclose(held, expected, atol=0.5)


def test_gradients_reach_every_part_of_the_placement() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=list(POSITIONS))["status"] == "ok"
        sampler = job.atlas.sampler(device="cpu")
        model = stackfit.StackPlacement(job.sections)
        model.angles_deg.data += 1.0
        fit_xy = torch.rand(len(POSITIONS), 6, 6, 2) * 40
        sampler(model.points(fit_xy)).inside.sum().backward()
        for part in (model.offset_mm, model.angles_deg, model.matrix, model.shift):
            assert part.grad is not None and torch.isfinite(part.grad).all()


def test_the_sampler_reads_what_the_plane_samples() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        sampler = job.atlas.sampler(device="cpu", regions=["STR"])
        plane = job.atlas.planes(0.15)
        y, x = np.mgrid[20:100:7, 20:140:9]
        xy = np.stack([x, y], axis=-1).astype(np.float64)
        points = torch.as_tensor(plane.points_um(xy), dtype=torch.float32)
        assert np.array_equal(sampler.labels(points).numpy(), plane.sample("annotation", xy=xy))
        read = sampler(points)
        inside_striatum = np.isin(plane.sample("annotation", xy=xy), job.atlas.regions("STR").ids)
        assert inside_striatum.any()
        assert np.allclose(read.distance("STR").numpy()[inside_striatum], 0.0)
        assert (read.distance("STR").numpy()[~inside_striatum] > 0).all()


def test_a_written_fit_puts_the_sections_where_the_model_has_them() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=list(POSITIONS))["status"] == "ok"
        model = stackfit.StackPlacement(job.sections)
        with torch.no_grad():
            model.offset_mm += torch.tensor([0.01, -0.02, 0.0])
            model.shift += torch.tensor([3.0, -2.0])
        result = job.write(model.proposals(), angles=model.angles)
        assert result.ok and sorted(result.written) == sorted(POSITIONS)
        for section, position, linear in zip(
            job.sections,
            model.positions_mm.detach().numpy(),
            model.linear.detach().numpy(),
            strict=True,
        ):
            assert section.position_mm == pytest.approx(float(position), abs=1e-4)
            assert np.allclose(section.fit_to_native, linear, atol=1e-3)


def test_a_fit_from_the_pieces_brings_a_moved_section_back() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=list(POSITIONS))["status"] == "ok"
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
            inside = read.inside[:, None]
            atlas = read["template"][:, None]
            loss = (
                0.3 * stackfit.losses.outline(inside, images.tissue, images.background)
                - stackfit.losses.correlation(images.stain, atlas, images.tissue)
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


def test_a_warp_field_starts_flat_and_its_proposal_is_the_map_it_bends() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=list(POSITIONS))["status"] == "ok"
        sections = job.sections
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        model = stackfit.StackPlacement(sections)
        warp = stackfit.WarpField(len(sections), (4, 4))
        linear = model.native(images.fit_xy)
        assert torch.equal(warp.native(linear), linear)
        with torch.no_grad():
            warp.grid[0, 0] += 0.5
        bent = warp.native(linear).detach()
        made = stackfit.warp_proposals(sections, images.rasters, bent)
        assert len(made) == len(sections) and made[0].deformation is not None
        assert float(warp.smoothness()[0]) == 0.0
