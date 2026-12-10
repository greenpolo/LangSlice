"""Prepared FireANTs fits run, one or several at once (:func:`fit_prepared`).

On a GPU several fits run on threads of this process, as many as the GPU
queue's slots; on the CPU one process each. A fit that fails is a
:class:`~langslice.core.fits.deformable.building.CandidateFailure`.
"""

from __future__ import annotations

from langslice.core.fits.deformable.building import (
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
    run_engine,
)


def run_fit(inputs: EngineInputs, settings: FitSettings) -> EngineResult:
    """The engine work of one prepared fit, on plain arrays (a pool worker runs it)."""
    return run_engine(inputs, settings)


def run_prepared(prepared: PreparedFit) -> DeformableRecord:
    """Run one prepared fit in this process and build its record."""
    return finish_fit(prepared, run_fit(*_engine_args(prepared)))


def _engine_args(prepared: PreparedFit) -> tuple[EngineInputs, FitSettings]:
    """The engine's inputs and settings of a fit; a :func:`prepare_warp` has none."""
    if prepared.inputs is None or prepared.settings is None:
        raise ValueError("A prepared warp has no engine fit to run")
    return prepared.inputs, prepared.settings
