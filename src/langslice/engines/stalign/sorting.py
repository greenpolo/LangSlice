"""STalign's two pixel sortings as an LDDMM mixture: :class:`StalignSorting`.

STalign 2.0 weighs each section pixel as matching, artifact or background
every few steps (Clifton et al. 2023). ``classic`` (its default) keeps the
three classes' spreads fixed, re-estimates their brightnesses from the last
weights and starts every pixel at matching weight 0.5; ``em`` measures the
matching variance from the residual (the others follow it in ratio), keeps
its priors from one weighing to the next with the matching prior at least
``pi_min``, starts every pixel at 1, and takes the background brightness
from the image border. Each weighing is one round of
:func:`~langslice.engines.stackfit.mixture.mixture_weights` at the
sorting's priors, variance and brightnesses; this class keeps STalign's
bookkeeping between the rounds, so ``LDDMMRegistration(mixture=sorting)``
sorts as STalign does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class _Em:
    """STalign's EM constants: the starting priors (matching, artifact,
    background), the least matching prior, the least prior, the variance
    floor and the share of rows and columns on each side that is the
    border."""

    priors: tuple[float, float, float] = (0.9, 0.05, 0.05)
    least_matching: float = 0.5
    least_prior: float = 1e-4
    variance_floor: float = 1e-12
    border_share: int = 20


EM = _Em()


@dataclass(frozen=True)
class _Classic:
    """STalign's classic starting weights (matching, artifact, background)
    and the share of the largest sum added to each prior."""

    weights: tuple[float, float, float] = (0.5, 0.1, 0.4)
    prior_floor: float = 1e-6


CLASSIC = _Classic()


class StalignSorting:
    """STalign's ``classic`` or ``em`` sorting of a fixed image ``(C, H, W)``,
    called as a mixture (``mixture(residual, fixed, observed)``).

    *spreads* are the classes' standard deviations (matching, background,
    artifact); *artifact* adds the artifact class to ``em`` (``classic``
    always has it); *background_mean* and *artifact_mean* fix a class's
    brightness (one per channel or one for all; None estimates it).
    :attr:`matching` is each pixel's last matching weight, ``(H, W)``."""

    def __init__(
        self,
        method: str,
        fixed: np.ndarray,
        *,
        spreads: tuple[float, float, float],
        artifact: bool = False,
        background_mean: float | None = None,
        artifact_mean: float | None = None,
    ) -> None:
        if method not in ("classic", "em"):
            raise ValueError("STalign's sortings are classic and em")
        held = np.asarray(fixed, np.float64)
        channels = held.shape[0]
        self.method = method
        self.spreads = spreads
        self.artifact = artifact or method == "classic"
        self.fixed_background = background_mean is not None
        self.fixed_artifact = artifact_mean is not None
        artifact_level = held.reshape(channels, -1).mean(1)
        background_level = _border_median(held) if method == "em" else artifact_level
        self.background = (
            background_level if background_mean is None else np.full(channels, background_mean)
        )
        self.artifact_level = (
            artifact_level if artifact_mean is None else np.full(channels, artifact_mean)
        )
        start = CLASSIC.weights if method == "classic" else (1.0, 0.0, 0.0)
        shape = held.shape[1:]
        self.weights = tuple(np.full(shape, value) for value in start)
        self.priors = np.asarray(EM.priors) / sum(EM.priors)
        self.variance: float | None = None

    @property
    def starting_weight(self) -> float:
        """The matching weight before the first weighing."""
        return float(self.weights[0].flat[0])

    @property
    def matching(self) -> np.ndarray:
        """Each pixel's matching weight as it stands, ``(H, W)``."""
        return self.weights[0]

    def __call__(self, residual: Any, fixed: Any, observed: Any) -> Any:
        """One weighing (module text) of the fit's *residual* ``(1, C, H, W)``."""
        import torch

        from langslice.engines.stackfit.mixture import mixture_weights

        miss = residual.detach().square().sum(dim=1)[0]
        values = fixed[0].detach()
        channels = values.shape[0]
        if self.method == "classic":
            matching, artifact, background = (torch.as_tensor(w).to(values) for w in self.weights)
            if not self.fixed_artifact:
                self.artifact_level = _mean_under(values, artifact)
            if not self.fixed_background:
                self.background = _mean_under(values, background)
            sums = torch.stack([matching.sum(), artifact.sum(), background.sum()])
            sums = sums + sums.max() * CLASSIC.prior_floor
            priors = (sums / sums.sum()).cpu().numpy()
            variance = self.spreads[0] ** 2
        else:
            if self.variance is None:
                self.variance = max(float(miss.mean()) / channels, EM.variance_floor)
            priors, variance = self.priors, self.variance
        level = values.new_tensor
        found = mixture_weights(
            residual,
            fixed,
            observed,
            background=level(self.background)[None],
            artifact=level(self.artifact_level)[None] if self.artifact else None,
            spreads=self.spreads,
            priors=(float(priors[0]), float(priors[2]), float(priors[1])),
            rounds=1,
            variance=variance,
        )
        matching, artifact, background = (
            found.matching[0, 0],
            found.artifact[0, 0],
            found.background[0, 0],
        )
        self.weights = tuple(w.cpu().double().numpy() for w in (matching, artifact, background))
        if self.method == "em":
            self._em_update(values, miss, matching, artifact, background)
        return found

    def _em_update(
        self, values: Any, miss: Any, matching: Any, artifact: Any, background: Any
    ) -> None:
        """STalign's M-step: the priors (the matching one at least its least),
        the artifact brightness when estimated, the matching variance."""
        import torch

        sums = torch.stack([matching.sum(), artifact.sum(), background.sum()])
        priors = (sums / sums.sum()).clamp_min(EM.least_prior).cpu().double().numpy()
        if priors[0] < EM.least_matching:
            rest = priors[1:] / priors[1:].sum() * (1.0 - EM.least_matching)
            priors = np.concatenate([[EM.least_matching], rest])
        self.priors = priors / priors.sum()
        if self.artifact and not self.fixed_artifact and float(sums[1]) > 1e-3:
            self.artifact_level = _mean_under(values, artifact)
        channels = values.shape[0]
        if float(sums[0]) > 0:
            measured = float((matching * miss).sum()) / (channels * float(sums[0]))
            self.variance = max(measured, EM.variance_floor)


def _mean_under(values: Any, weight: Any) -> np.ndarray:
    """Each channel's mean of *values* ``(C, H, W)`` under *weight* ``(H, W)``."""
    return ((values * weight).sum(dim=(1, 2)) / weight.sum()).cpu().double().numpy()


def _border_median(values: np.ndarray) -> np.ndarray:
    """Each channel's lower median over the image's border: the outer
    twentieth of the rows and of the columns on each side (STalign's
    background brightness)."""
    channels, height, width = values.shape
    rows, cols = max(1, height // EM.border_share), max(1, width // EM.border_share)
    border = np.zeros((height, width), dtype=bool)
    border[:rows] = border[-rows:] = True
    border[:, :cols] = border[:, -cols:] = True
    held = values[:, border].reshape(channels, -1)
    middle = (held.shape[1] - 1) // 2
    return np.partition(held, middle, axis=1)[:, middle]
