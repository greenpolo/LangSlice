"""Prepared FireANTs fits run, one or several at once (:func:`fit_prepared`).

On a GPU several fits run on threads of this process, as many as the GPU
queue's slots; on the CPU one process each. A fit that fails is a
:class:`~langslice.core.fits.deformable.building.CandidateFailure`.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from langslice.core.failures import ENGINE_FAILURES
from langslice.core.fits.deformable.building import (
    CandidateFailure,
    EngineInputs,
    EngineResult,
    PreparedFit,
    finish_fit,
)
from langslice.core.fits.deformable.record import (
    DeformableRecord,
)
from langslice.core.fits.deformable.settings import (
    FitSettings,
)
from langslice.engines._fireants.engine import (
    engine_worker,
    fit_device,
    run_engine,
)
from langslice.engines._shared.stain import FIT_THREADS
from langslice.runtime.gpu import (
    gpu_slots,
)
from langslice.runtime.machine import section_workers
from langslice.runtime.pool import WorkerPool


def run_fit(inputs: EngineInputs, settings: FitSettings) -> EngineResult:
    """The engine work of one prepared fit, on plain arrays (a pool worker runs it)."""
    return run_engine(inputs, settings)


def run_prepared(prepared: PreparedFit) -> DeformableRecord:
    """Run one prepared fit in this process and build its record."""
    return finish_fit(prepared, run_fit(*_engine_args(prepared)))


def run_or_fail(
    prepared: PreparedFit,
) -> DeformableRecord | CandidateFailure:
    """Run one prepared fit in this process; one that fails is not raised.

    Parameters
    ----------
    prepared
        The fit (:func:`prepare_fit`).

    Returns
    -------
    DeformableRecord or CandidateFailure
        Its record, or what failed.
    """
    try:
        return run_prepared(prepared)
    except ENGINE_FAILURES as exc:
        failure = f"{type(exc).__name__}: {exc}"
        return CandidateFailure(_engine_args(prepared)[1], failure)


def fit_prepared(
    prepared: Sequence[PreparedFit],
    *,
    max_workers: int | None = None,
) -> list[DeformableRecord | CandidateFailure]:
    """Run already prepared fits, in order.

    The prepared fits may come from different sections, section images or
    settings. A failing fit comes back as a :class:`CandidateFailure`. On a GPU
    the fits run at once on threads of this process, as many as the GPU
    queue's slots (``runtime.gpu.gpu_slots``; workers would each pay for
    their own CUDA start). On the CPU they
    run concurrently, one process each: every worker fits on
    :data:`~langslice.engines._shared.stain.FIT_THREADS` threads
    (identical inputs give identical fields), so by default there are as many
    workers as that leaves room for, at most one per fit.
    """
    if not prepared:
        return []
    results: list[DeformableRecord | CandidateFailure] = []
    if fit_device() == "cuda":
        workers = min(len(prepared), gpu_slots())
        with ThreadPoolExecutor(workers, thread_name_prefix="gpu-fit") as pool:
            return list(pool.map(run_or_fail, prepared))
    workers = max_workers or section_workers(len(prepared), FIT_THREADS)
    with WorkerPool(workers, initializer=engine_worker) as pool:
        futures = [pool.submit(run_fit, *_engine_args(p)) for p in prepared]
        for item, future in zip(prepared, futures, strict=True):
            try:
                results.append(finish_fit(item, future.result()))
            except ENGINE_FAILURES as exc:
                results.append(
                    CandidateFailure(_engine_args(item)[1], f"{type(exc).__name__}: {exc}")
                )
    return results


def _engine_args(prepared: PreparedFit) -> tuple[EngineInputs, FitSettings]:
    """The engine's inputs and settings of a fit; a :func:`prepare_warp` has none."""
    if prepared.inputs is None or prepared.settings is None:
        raise ValueError("A prepared warp has no engine fit to run")
    return prepared.inputs, prepared.settings
