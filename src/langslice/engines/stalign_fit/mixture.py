"""STalign's two EM mixture weightings as an LDDMM mixture: :class:`StalignMixture`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class _Em:
    """STalign's EM constants: the starting priors (matching, artifact, background), the least
    matching prior, the least prior, the variance floor and the border's share of rows and columns
    per side.
    """

    priors: tuple[float, float, float] = (0.9, 0.05, 0.05)
    least_matching: float = 0.5
    least_prior: float = 1e-4
    variance_floor: float = 1e-12
    border_share: int = 20


EM = _Em()


@dataclass(frozen=True)
class _Classic:
    """STalign's classic starting weights (matching, artifact, background) and prior share."""

    weights: tuple[float, float, float] = (0.5, 0.1, 0.4)
    prior_floor: float = 1e-6


CLASSIC = _Classic()


class StalignMixture:
    """STalign's ``classic`` or ``em`` mixture weighting of the fixed image, called as an LDDMM
    mixture (``mixture(residual, fixed, observed)``); one per fit, as it keeps the fit's weights.

    *spreads* are the classes' standard deviations (matching, background, artifact); *artifact* adds
    the artifact class to ``em`` (``classic`` always has it); *background_mean* and *artifact_mean*
    fix a class's brightness (one per channel or one for all; None estimates it from the fixed image
    at the first weighing). :attr:`matching` is each pixel's last matching weight, ``(H, W)`` (None
    before the first weighing).
    """

    def __init__(
        self,
        method: str,
        *,
        spreads: tuple[float, float, float],
        artifact: bool = False,
        background_mean: float | None = None,
        artifact_mean: float | None = None,
    ) -> None:
        if method not in ("classic", "em"):
            raise ValueError("STalign's mixture weightings are classic and em")
        self.method = method
        self.spreads = spreads
        self.artifact = artifact or method == "classic"
        self.background_mean = background_mean
        self.artifact_mean = artifact_mean
        self.fixed_background = background_mean is not None
        self.fixed_artifact = artifact_mean is not None
        self.background = np.zeros(0)
        self.artifact_level = np.zeros(0)
        self.weights: tuple[Any, ...] = ()
        self.priors = np.asarray(EM.priors) / sum(EM.priors)
        self.variance: float | None = None

    @property
    def starting_weight(self) -> float:
        """The matching weight before the first weighing."""
        return float((CLASSIC.weights if self.method == "classic" else (1.0, 0.0, 0.0))[0])

    @property
    def matching(self) -> np.ndarray | None:
        """Each pixel's matching weight as it stands, ``(H, W)``."""
        return self.weights[0].detach().cpu().double().numpy() if self.weights else None

    def _start(self, values: Any) -> None:
        """The classes' levels and starting weights from the fixed image ``(C, H, W)``, a tensor;
        the weights stay on its device between weighings."""
        import torch

        fixed = values.cpu().double().numpy()
        channels = fixed.shape[0]
        artifact_level = fixed.reshape(channels, -1).mean(1)
        background_level = _border_median(fixed) if self.method == "em" else artifact_level
        self.background = (
            background_level
            if self.background_mean is None
            else np.full(channels, self.background_mean)
        )
        self.artifact_level = (
            artifact_level if self.artifact_mean is None else np.full(channels, self.artifact_mean)
        )
        start = CLASSIC.weights if self.method == "classic" else (1.0, 0.0, 0.0)
        self.weights = tuple(
            torch.full(fixed.shape[1:], value, dtype=values.dtype, device=values.device)
            for value in start
        )

    def __call__(self, residual: Any, fixed: Any, observed: Any) -> Any:
        """One weighing of the fit's *residual* ``(1, C, H, W)``."""
        import torch

        from langslice.engines.stackfit.mixture import mixture_weights

        miss = residual.detach().square().sum(dim=1)[0]
        values = fixed[0].detach()
        if not self.weights:
            self._start(values)
        channels = values.shape[0]
        if self.method == "classic":
            matching, artifact, background = (w.to(values) for w in self.weights)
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
        self.weights = (matching, artifact, background)
        if self.method == "em":
            self._em_update(values, miss, matching, artifact, background)
        return found

    def _em_update(
        self, values: Any, miss: Any, matching: Any, artifact: Any, background: Any
    ) -> None:
        """STalign's M-step: the priors, the artifact brightness if estimated, the variance."""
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
    """Each channel's lower median over the image's border (outer twentieth of rows, columns)."""
    channels, height, width = values.shape
    rows, cols = max(1, height // EM.border_share), max(1, width // EM.border_share)
    border = np.zeros((height, width), dtype=bool)
    border[:rows] = border[-rows:] = True
    border[:, :cols] = border[:, -cols:] = True
    held = values[:, border].reshape(channels, -1)
    middle = (held.shape[1] - 1) // 2
    return np.partition(held, middle, axis=1)[:, middle]
