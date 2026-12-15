"""The settings and results of the STalign calls, which LangSlice's
:class:`~langslice.engines.lddmm.engine.LDDMMRegistration` runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from langslice.engines.sorting import Sorting


@dataclass(frozen=True)
class Machine:
    """Where and how a fit runs: ``device`` (``auto``, ``cpu``, ``cuda`` or a numbered GPU such as
    ``cuda:1``) and the ``threads`` STalign may use.
    """

    device: str
    threads: int


@dataclass(frozen=True)
class LddmmSettings:
    """The settings of the 2-D fit: ``kernel_um`` (the velocity kernel's width ``a``),
    ``displacement_um`` (``sigma_disp``), ``iterations``, ``time_steps`` (``nt``),
    ``refit_transform`` (False holds the in-plane transform at the start affine: ``epL`` and ``epT``
    zero), ``sorting`` (the values set for the pixel classes), ``mixture_classes`` (``MAB``, ``MB``
    or ``M``; None: STalign's published sorting) and ``landmark_sd_um`` (``sigmaP``, STalign's
    default).
    """

    kernel_um: float
    displacement_um: float
    iterations: int
    refit_transform: bool
    sorting: Sorting = field(default_factory=Sorting)
    mixture_classes: str | None = None
    time_steps: int = 4
    landmark_sd_um: float = 20.0


@dataclass(frozen=True)
class LddmmResult:
    """What a 2-D fit gives back: ``source_um`` ``(N, 2)`` (the source point the map takes each
    query point to), STalign's final sorting of the target's pixels (``match_weights``,
    ``background_weights``, ``artifact_weights``), the settings ``chosen`` from the images, the
    ``device`` and precision, ``seconds`` and ``gpu_wait_s`` (the wait for the GPU queue).
    """

    source_um: np.ndarray
    match_weights: np.ndarray
    background_weights: np.ndarray
    artifact_weights: np.ndarray
    chosen: Mapping[str, object]
    device: str
    seconds: float
    gpu_wait_s: float
