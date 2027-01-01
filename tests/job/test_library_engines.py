"""``langslice.engines`` as library calls: a deformation made at a new plane moves its section in
the same write, SPOmiAlign's transforms land near the truth without writing, and Elastix fits
sections together in its workers as it fits them one at a time. The truth is where the slab
job's sections really sit, worked out from how ``render_section`` drew them, so no engine is in
the oracle."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from langslice import engines
from langslice.core.refusal import RefusedError
from tests.allen_slab import PIXELS_TO_PLANE, SECTION_MM_PER_PX, SMOOTH_FIELD, AllenSlab, plane_of
from tests.slab_job import POSITIONS, SECTION_SHRINK, fit_affine, place_affine, slab_job

SECTION = "s0.png"


def true_native_map(fixed_size: tuple[int, int]) -> np.ndarray:
    """``(H, W, 2)``: the native atlas pixel ``[x, y]`` each fixed image grid pixel of a slab job
    section shows, under ``SMOOTH_FIELD``."""
    drawn = [(np.arange(n) + 0.5) / SECTION_SHRINK - 0.5 for n in fixed_size]
    grid_x, grid_y = (a.astype(np.float32) for a in np.meshgrid(*drawn))
    pushed = cv2.remap(SMOOTH_FIELD().astype(np.float32), grid_x, grid_y, cv2.INTER_LINEAR)
    placed = np.stack([grid_x, grid_y], axis=-1) + pushed / SECTION_MM_PER_PX
    return placed @ PIXELS_TO_PLANE[:2, :2].T + PIXELS_TO_PLANE[:2, 2]


def mean_error_px(native_map: np.ndarray, truth: np.ndarray, position_mm: float) -> float:
    """The mean distance in native atlas pixels from *native_map* to *truth* over the pixels
    well inside the tissue of the atlas plane at *position_mm*."""
    labels = (AllenSlab().annotation[plane_of(position_mm)] > 0).astype(np.float32)
    x, y = (truth[..., axis].astype(np.float32) for axis in (0, 1))
    seen = cv2.remap(labels, x, y, cv2.INTER_NEAREST)
    inside = cv2.erode((seen > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return float(np.linalg.norm(native_map - truth, axis=-1)[inside].mean())


def test_a_deformation_made_at_a_new_plane_moves_the_section_in_the_same_write() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        moved_to = POSITIONS[SECTION] + 0.05
        bent = section.deformation_from(section.native_xy() + 0.5, position_mm=moved_to)
        assert bent.position_mm == pytest.approx(moved_to)
        written = job.write([bent])
        assert written.ok and written.rows[0]["status"] == "ok", written
        held = job.section(SECTION)
        assert held.position_mm == pytest.approx(moved_to) and held.deformation is not None
        tilted = held.deformation_from(held.native_xy(), position_mm=moved_to, angles=(3.0, 0.0))
        assert job.write([tilted]).ok
        held = job.section(SECTION)
        assert held.angles == (3.0, 0.0) and held.deformation is not None


@pytest.mark.slow
def test_spomialign_gives_transforms_near_the_truth_without_writing() -> None:
    from langslice.engines.spomialign_fit.engine import weights_missing

    if weights_missing():
        pytest.skip("SPOmiAlign's RoMa weights are not downloaded")
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        truth = true_native_map(job.section(SECTION).fixed_size)
        before = job.section(SECTION).affine
        made = engines.spomialign([job.section(SECTION), job.section("s1.png")])
        assert len(made) + len(made.failed) == 2 and job.section(SECTION).affine == before
        for registration in made:
            assert registration.kind == "affine"
            assert mean_error_px(registration.map, truth, POSITIONS[registration.id]) < 1.5
        assert all(miss.refusal.message for miss in made.failed)
        with pytest.raises(RefusedError, match="both"):
            engines.spomialign(job.section(SECTION), fit="both")


@pytest.mark.slow
def test_elastix_fits_sections_together_in_its_workers_as_one_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On sixteen cores and enough memory two sections fit at once, each in a worker process."""
    from langslice.engines import elastix as elastix_engine

    monkeypatch.setenv("LANGSLICE_CPU_CORES", "16")
    monkeypatch.setattr(elastix_engine, "free_memory_gib", lambda: 64.0)
    with slab_job(positions=POSITIONS) as job:
        sections = [job.section(name) for name in POSITIONS]
        method = engines.ElastixAffineRegistration()
        assert method.parallel_fits == 2
        together = engines.register(sections, method)
        assert not together.failed and len(together) == len(sections)
        for section, beside in zip(sections, together, strict=True):
            assert np.array_equal(engines.register(section, method)[0].matrix, beside.matrix)
