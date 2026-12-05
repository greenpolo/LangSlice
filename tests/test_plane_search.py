"""The batched plane search finds the plane a section was cut from, and the job's
``search_planes`` runs it on a section and writes nothing."""

from __future__ import annotations

import numpy as np

from langslice.core.fits.plane_search import SearchSettings, search, section_points

RESOLUTION_UM = 50.0
DEPTH, ROWS, COLUMNS = 24, 64, 64


def _volume() -> np.ndarray:
    """Discs whose sizes and places change with depth, so each plane differs."""
    rows, columns = np.mgrid[0:ROWS, 0:COLUMNS]
    planes = []
    for depth in range(DEPTH):
        one = np.zeros((ROWS, COLUMNS), dtype=np.float32)
        for centre_row, centre_column, radius, value in (
            (20 + depth // 2, 24, 6 + depth // 3, 0.9),
            (40, 40 - depth // 2, 12 - depth // 4, 0.5),
            (30, 30, 22, 0.25),
        ):
            inside = (rows - centre_row) ** 2 + (columns - centre_column) ** 2 <= radius**2
            one[inside & (one == 0)] = value
        planes.append(one)
    return np.stack(planes)


def _native_to_um(depth_index: float) -> np.ndarray:
    """A coronal plane's map from native pixels ``[column, row, 1]`` to atlas
    micrometres in the volume's axis order (depth, row, column)."""
    return np.array(
        [
            [0.0, 0.0, depth_index * RESOLUTION_UM],
            [0.0, RESOLUTION_UM, 0.0],
            [RESOLUTION_UM, 0.0, 0.0],
        ]
    )


def test_the_best_plane_is_the_one_the_section_was_cut_from() -> None:
    volume = _volume()
    cut = 14
    section = volume[cut] * 255.0
    points = section_points(section, fit_px_um=RESOLUTION_UM, step_um=RESOLUTION_UM)
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    nudged = identity + np.array([[0.0, 0.0, 1.5], [0.0, 0.0, -1.0]])
    scored = search(
        points,
        [_native_to_um(index) for index in range(DEPTH)],
        volume,
        [RESOLUTION_UM] * 3,
        [identity, nudged],
        native_px_um=RESOLUTION_UM,
        reference_scale=1.0,
        device="cpu",
        settings=SearchSettings(first_steps=20, final_steps=30),
    )
    assert int(np.argmax(scored.scores)) == cut
    assert scored.maps.shape == (DEPTH, 2, 3)
    assert np.all(scored.information >= scored.scores - 1e-9)


def test_a_job_scores_planes_for_a_section_and_writes_nothing() -> None:
    from tests.synthetic_job import synthetic_job

    with synthetic_job() as job:
        before = job.status()["rows"]
        found = job.context.fits.search_planes(
            "s1.png", [(0.1, 0.0, 0.0), (0.15, 0.0, 0.0), (0.2, 0.0, 0.0)], rotations_deg=(0.0,)
        )
        assert [row.position_mm for row in found.rows] == [0.1, 0.15, 0.2]
        assert found.starts == 25
        assert found.best() in found.rows
        assert job.status()["rows"] == before
