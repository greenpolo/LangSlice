"""A landmark warp: the tissue at each source point of a look picture lands on its target and
hold points stay; points that are not ``(N, 2)`` finite numbers, or landmarks the kernel cannot
interpolate, are refused and nothing is written; a non-finite number is never written."""

from __future__ import annotations

import math

import numpy as np

from tests.refusals import refused
from tests.slab_job import POSITIONS, TRUE_PLACEMENT, place_affine, slab_job

SECTION = next(iter(POSITIONS))
MOVE_PX = np.array([4.0, 3.0])


def test_the_tissue_at_each_source_point_lands_on_its_target_and_holds_stay() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        shown = job.look(mode="overlay", sections=[SECTION]).pictures[0]
        assert shown.frame is not None
        frame = shown.frame.of_section(SECTION)
        x0, y0, x1, y1 = frame.bounds
        middle = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        source = frame.to_native([middle])
        mapped = section.native_xy()
        near = np.linalg.norm(mapped - source[0], axis=-1)
        row, col = np.unravel_index(near.argmin(), near.shape)
        source = mapped[row, col][None]
        hold = source + np.array([[-50.0, -40.0], [50.0, -40.0], [-50.0, 40.0], [50.0, 40.0]])
        moved = section.landmark_warp(source, source + MOVE_PX, hold_xy=hold, note="nudge")
        assert job.write([moved]).ok
        after = job.section(SECTION).native_xy()
        assert np.allclose(after[row, col] - mapped[row, col], MOVE_PX, atol=0.05)
        for point in hold:
            near = np.linalg.norm(mapped - point, axis=-1)
            at = np.unravel_index(near.argmin(), near.shape)
            assert np.abs(after[at] - mapped[at]).max() < 0.5


def test_points_that_cannot_be_read_or_interpolated_are_refused() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        point = section.native_xy()[50, 50][None]
        for given, words in (
            ((point, point[:, :1]), "shape"),
            ((point, np.concatenate([point, point])), "one point per landmark"),
            ((point * math.nan, point), "finite"),
            ((np.concatenate([point, point]), np.concatenate([point, point + 1])), "interpolated"),
            ((point, point + 1e5), "target_xy .* lies off the native atlas plane"),
            ((point - 1e5, point), "source_xy .* lies off the native atlas plane"),
        ):
            with refused(words):
                section.landmark_warp(*given)
        assert job.section(SECTION).deformation is None


def test_a_non_finite_number_is_refused_and_nothing_is_written() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        for made in (
            lambda: section.placed_at(math.nan),
            lambda: section.placed_at(np.float32(math.nan)),
            lambda: section.transform_from(TRUE_PLACEMENT * math.nan),
            lambda: job.write([section.placed_at(0.7)], angles=(math.nan, 0.0)),
        ):
            with refused("finite"):
                made()
        held = job.section(SECTION)
        assert held.position_mm == POSITIONS[SECTION] and held.affine is None
