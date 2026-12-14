"""STalign fits run in worker processes, so fits on several threads never share one torch."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from langslice.engines._stalign import engine

pytestmark = pytest.mark.slow


def _request(shift_px: int) -> engine.LddmmRequest:
    rows = np.arange(32) * 50.0
    cols = np.arange(32) * 50.0
    yy, xx = np.mgrid[0:32, 0:32]
    source = np.exp(-((yy - 16) ** 2 + (xx - 16) ** 2) / 40.0)[None]
    target = np.exp(-((yy - 16 - shift_px) ** 2 + (xx - 16) ** 2) / 40.0)[None]
    return engine.LddmmRequest(
        source=source,
        source_rows_um=rows,
        source_cols_um=cols,
        target=target,
        target_rows_um=rows,
        target_cols_um=cols,
        start=np.eye(3),
        query_um=np.array([[800.0, 800.0]]),
        settings=engine.LddmmSettings(
            kernel_um=200.0, displacement_um=94.0, iterations=5, refit_transform=False
        ),
        machine=engine.Machine("cpu", 1),
    )


def test_fits_on_several_threads_each_land_on_their_own_shift_from_the_stalign_workers() -> None:
    shifts_px = range(4)
    with ThreadPoolExecutor(4) as threads:
        results = list(threads.map(engine.run_lddmm, [_request(k) for k in shifts_px]))
    for shift_px, result in zip(shifts_px, results, strict=True):
        row_um, col_um = result.source_um[0]
        assert row_um == pytest.approx(800.0 - 50.0 * shift_px, abs=12.0)
        assert col_um == pytest.approx(800.0, abs=5.0)
