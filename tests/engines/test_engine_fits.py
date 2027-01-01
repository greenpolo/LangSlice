"""The engines fitted on the slab: Elastix's affine takes a start, its parameter map, a rigid
transform and a metric per channel; its B-spline and FireANTs recover the slab's known field,
FireANTs takes its own settings, both fit a channel where the first is flat, and a warp written
starts from the linear placement and leaves it as it was."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from langslice import engines
from tests.registration_calls import elastix, fireants, registered
from tests.slab_job import POSITIONS, fit_affine, slab_job

pytestmark = pytest.mark.slow

SECTION = "s0.png"
BUMPS = {(90, 96): [1.8, 0.6], (102, 174): [-1.0, -1.4]}
COARSE: dict[str, Any] = {"edges": False, "spacing_um": 40.0}


def flat_first(job: Any, section: Any) -> tuple[np.ndarray, np.ndarray]:
    """The section image and the atlas plane each after a flat channel, channels last."""
    fixed = np.asarray(section.image("preprocessed").array, np.float32)
    moving = np.asarray(job.atlas.reslice(section.slice_plane, "nissl").array, np.float32)
    return (
        np.stack([np.full_like(fixed, 128.0), fixed], -1),
        np.stack([np.full_like(moving, 0.5), moving], -1),
    )


def test_the_elastix_affine_takes_a_start_its_map_a_rigid_transform_and_channel_metrics() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        plain = elastix(section)[0]
        rigid = elastix(section, transform="rigid")[0]
        before = np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]])
        step = (np.linalg.inv(before) @ np.vstack([rigid.matrix[:2], [0.0, 0.0, 1.0]]))[:2, :2]
        assert np.allclose(step.T @ step, np.eye(2), atol=1e-6)
        moved = section.fixed_to_moving.copy()
        moved[:, 2] += [3.0, 0.0]
        start = section.transform_from(moved)
        held = elastix(
            section, initial_transform=start, parameters={"MaximumNumberOfIterations": 0}
        )[0]
        assert np.allclose(held.matrix, moved, atol=0.05) and not np.allclose(plain.matrix, moved)
        fixed, moving = flat_first(job, section)

        def shift(**options: Any) -> np.ndarray:
            made = elastix(section, edges=False, initial_transform=start, **options)
            assert len(made) == 1 and not made.failed, made.failed
            return made[0].matrix[:, 2] - section.fixed_to_moving[:, 2]

        assert shift(fixed=fixed[..., 0], moving=moving[..., 0]) == pytest.approx([3, 0], abs=0.05)
        assert shift(fixed=fixed, moving=moving, weights=[1.0, 0.5]) == pytest.approx(
            [0, 0], abs=0.3
        )
        shift(fixed=fixed, moving=moving, metric=["mutual_information", "mean_squares"])


def test_the_bspline_and_fireants_recover_the_known_field_on_the_channel_that_holds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        native = section.native_xy()
        fixed, moving = flat_first(job, section)
        flat: dict[str, Any] = {"fixed": fixed[..., 0], "moving": moving[..., 0], **COARSE}
        paired: dict[str, Any] = {"fixed": fixed, "moving": moving, **COARSE}
        bspline = engines.ElastixBSplineRegistration(parameters={"MaximumNumberOfIterations": 20})
        warped = registered(section, bspline, **COARSE)
        assert len(warped) == 1 and not warped.failed, warped.failed
        assert list(tmp_path.iterdir()) == []
        for at, expected in BUMPS.items():
            assert (warped[0].map - native)[at] == pytest.approx(expected, abs=0.5)
        syn = engines.FireantsSyNRegistration(iterations=(80, 50, 25))
        for method in (bspline, syn):
            alone, both = registered(section, method, **flat), registered(section, method, **paired)
            assert not alone.failed and not both.failed, (alone.failed, both.failed)
            assert np.allclose((alone[0].map - native)[90, 96], 0.0, atol=0.05)
            bent = (both[0].map - native)[90, 96]
            assert bent[0] > 0.3 and (method is syn or bent == pytest.approx([1.8, 0.6], abs=0.5))
        linear = section.affine
        assert job.write(warped).ok
        warp = job.section(SECTION).deformation
        assert warp is not None and [step.start for step in warp.steps] == ["linear"]
        assert warp.steps[0].settings["method"] == "ElastixBSplineRegistration"
        assert job.section(SECTION).affine == linear
        brief = registered(
            section, engines.FireantsSyNRegistration(iterations=(0, 1)), spacing_um=40.0
        )
        full = fireants(section)
        assert not brief.failed and not full.failed, (brief.failed, full.failed)
        short, long = (brief[0].map - native)[90, 96], (full[0].map - native)[90, 96]
        assert long == pytest.approx(BUMPS[90, 96], abs=0.5)
        assert long[0] > 0.3 and np.linalg.norm(long) > 3 * np.linalg.norm(short)
