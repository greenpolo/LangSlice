"""The settings and results of the STalign calls, which LangSlice's
:class:`~langslice.engines._lddmm.engine.LDDMMRegistration` runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from langslice.engines._shared.sorting import Sorting


@dataclass(frozen=True)
class Machine:
    """Hold where and how a fit runs.

    Parameters
    ----------
    device
        ``auto``, ``cpu``, ``cuda`` or a numbered GPU such as ``cuda:1``.
    threads
        The threads STalign may use.
    """

    device: str
    threads: int


@dataclass(frozen=True)
class LddmmSettings:
    """Hold the settings of the 2-D fit.

    Parameters
    ----------
    kernel_um
        The width of the kernel that smooths the velocity (``a``), um.
    displacement_um
        The displacement scale (``sigma_disp``), um.
    iterations
        Gradient-descent steps.
    time_steps
        The time steps the velocity is integrated over (``nt``).
    refit_transform
        Whether the in-plane transform is fitted too; False holds it at the
        start affine (``epL`` and ``epT`` zero).
    sorting
        The values set for the pixel classes' spreads and brightnesses.
    mixture_classes
        The classes of STalign's mixture (``MAB``, ``MB`` or ``M``), or None
        for its published sorting.
    landmark_sd_um
        How far a landmark pair may stay apart (``sigmaP``, um; STalign's default).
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
    """Hold what a 2-D fit gives back.

    Parameters
    ----------
    source_um
        The source point the map takes each query point to, ``(N, 2)``.
    match_weights, background_weights, artifact_weights
        STalign's final sorting of the target's pixels.
    chosen
        The settings chosen from the images (plain values).
    device
        The device and precision the fit ran at.
    seconds
        How long the call took.
    gpu_wait_s
        How long it waited for the GPU queue.
    """

    source_um: np.ndarray
    match_weights: np.ndarray
    background_weights: np.ndarray
    artifact_weights: np.ndarray
    chosen: Mapping[str, object]
    device: str
    seconds: float
    gpu_wait_s: float
