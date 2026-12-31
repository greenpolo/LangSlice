"""Registration opened to a script's own pieces: a method of its own, masks
of its own, an atlas image of its own, a start of its own, Elastix's whole
parameter map and its B-spline, FireANTs' own settings."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    RegistrationResult,
    after_initial,
    on_fixed_grid,
)
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.job.masks import AtlasMask
from tests.allen_slab import STR
from tests.registration_calls import elastix, fireants, stain
from tests.slab_job import POSITIONS, fit_affine, slab_job

pytestmark = pytest.mark.slow

SECTION = "s0.png"


class Shift:
    """A method of the test's own: a shift of the fixed points, as a field or an affine."""

    def __init__(self, shift_mm: float, *, field: bool) -> None:
        self.shift_mm = shift_mm
        self.field = field
        self.seen: list[Any] = []

    def register(
        self,
        fixed: Image,
        moving: Image,
        *,
        initial_transform: Transform | None = None,
        fixed_mask: Any = None,
        moving_mask: Any = None,
        metric: Any = None,
        regularizer: Any = None,
        weights: Sequence[float] | None = None,
    ) -> RegistrationResult:
        grid = on_fixed_grid(
            fixed,
            moving,
            initial_transform=initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
        )
        self.seen.append(grid)
        if self.field:
            displacement = np.zeros((*grid.fixed.shape[:2], 2), dtype=np.float32)
            displacement[..., 0] = self.shift_mm
            step: Transform = DisplacementField(grid.field_image(displacement))
        else:
            step = AffineTransform(np.array([[1.0, 0.0, self.shift_mm], [0, 1, 0], [0, 0, 1]]))
        return RegistrationResult(after_initial(initial_transform, step), "Shift")


def test_a_method_of_your_own_gives_a_deformation_and_an_affine() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        shifting = Shift(0.1, field=True)
        made = engines.register(section, shifting)
        assert len(made) == 1 and not made.failed and shifting.seen
        assert made[0].warp is not None
        native = section.native_xy()
        scale = section.fixed_to_moving[0, 0]
        expected_px = 0.1 / section.spacing_mm * scale
        moved = (made[0].map - native).reshape(-1, 2).mean(axis=0)
        assert moved[0] == pytest.approx(expected_px, abs=0.05)
        assert abs(moved[1]) < 0.1 * expected_px
        translated = engines.register(section, Shift(0.2, field=False))
        assert len(translated) == 1 and translated[0].transform is not None
        step = translated[0].matrix - section.fixed_to_moving
        assert np.allclose(step[:, :2], 0.0, atol=1e-6)
        assert step[0, 2] == pytest.approx(0.2 / section.spacing_mm * scale, abs=0.05)
        assert abs(step[1, 2]) < 0.1


def test_nothing_is_masked_unless_the_caller_gives_a_mask() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        bare = Shift(0.0, field=True)
        engines.register(section, bare)
        assert bare.seen[0].fixed_mask is None and bare.seen[0].moving_mask is None
        whole = Shift(0.0, field=True)
        engines.register(section, whole, preprocess=(stain(section),))
        assert whole.seen[0].fixed_mask is None and whole.seen[0].moving_mask is None
        without = Shift(0.0, field=True)
        striatum = AtlasMask.from_regions(job.atlas.regions(["STR"]))
        engines.register(section, without, moving_mask=~striatum, preprocess=(stain(section),))
        held = np.asarray(without.seen[0].moving_mask)
        assert held.sum() < held.size and held.sum() > held.size / 2
        labels = job.atlas.reslice(section.slice_plane, "annotation")
        assert (np.asarray(labels.array) == STR).any()


def test_an_atlas_image_of_your_own_is_fitted_and_sampled_by_name() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        name = job.atlas.add_image("painted", regions={"root": 0.2, "CTX": 1.0})
        assert name in job.atlas.images
        plane = np.asarray(job.atlas.reslice(section.slice_plane, "painted").array)
        assert plane.max() > 0.9 and np.isclose(plane[plane > 0].min(), 0.2, atol=0.05)
        painted = elastix(section, moving="painted")
        plain = elastix(section)
        assert len(painted) == 1 and not painted.failed
        assert not np.allclose(painted[0].matrix, plain[0].matrix, atol=0.05)


def test_elastix_takes_a_start_its_parameter_map_and_a_rigid_transform() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        plain = elastix(section)[0]
        rigid = elastix(section, transform="rigid")[0]
        before = np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]])
        after = np.vstack([rigid.matrix[:2], [0.0, 0.0, 1.0]])
        step = (np.linalg.inv(before) @ after)[:2, :2]
        assert np.allclose(step.T @ step, np.eye(2), atol=1e-6)
        moved = section.fixed_to_moving.copy()
        moved[:, 2] += [3.0, 0.0]
        started = elastix(
            section, initial_transform=moved, parameters={"MaximumNumberOfIterations": 0}
        )[0]
        assert np.allclose(started.matrix, moved, atol=0.05)
        assert not np.allclose(plain.matrix, started.matrix)


def test_elastix_and_fireants_recover_the_known_field_and_fireants_takes_its_own_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_bump, second_bump = (90, 96), (102, 174)
    working = tmp_path / "working"
    working.mkdir()
    monkeypatch.chdir(working)
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        native = section.native_xy()
        warped = engines.register(
            section,
            engines.ElastixBSplineRegistration(parameters={"MaximumNumberOfIterations": 20}),
            preprocess=(stain(section, edges=False, spacing_um=40.0),),
        )
        assert len(warped) == 1 and not warped.failed, warped.failed
        assert list(working.iterdir()) == []
        moved = warped[0].map - native
        assert moved[first_bump] == pytest.approx([1.8, 0.6], abs=0.5)
        assert moved[second_bump] == pytest.approx([-1.0, -1.4], abs=0.5)
        assert job.write(warped).ok
        brief = engines.register(
            section,
            engines.FireantsSyNRegistration(iterations=(0, 1)),
            preprocess=(stain(section, spacing_um=40.0),),
        )
        full = fireants(section)
        assert len(brief) == 1 and not brief.failed, brief.failed
        assert len(full) == 1 and not full.failed, full.failed
        short = (brief[0].map - native)[first_bump]
        long = (full[0].map - native)[first_bump]
        assert long == pytest.approx([1.8, 0.6], abs=0.5)
        assert long[0] > 0.3 and np.linalg.norm(long) > 3 * np.linalg.norm(short)


def test_a_taper_fades_a_methods_deformation_beyond_the_regions() -> None:
    from langslice.job.masks import SectionMask

    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        regions = job.atlas.regions(["STR"])
        near = SectionMask.from_regions(section, regions).dilate(100)
        taper = near.taper(100)
        assert np.all(taper.weights[near.inside] == 1.0)
        assert taper.weights.min() == 0.0 and 0.0 < taper.fraction < 1.0
        native = section.native_xy()
        whole = engines.register(section, Shift(0.1, field=True))[0].map - native
        faded = engines.register(section, Shift(0.1, field=True), taper=taper)[0].map - native
        outside = taper.weights == 0.0
        assert np.allclose(faded[near.inside], whole[near.inside], atol=1e-6)
        assert np.allclose(faded[outside], 0.0, atol=1e-6)
        refused = engines.register(section, Shift(0.1, field=False), taper=taper)
        assert not refused and refused.failed[0].refusal.code == "BAD_ARGUMENT"
