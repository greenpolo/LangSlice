"""Per-pixel weights from a three-class mixture: :func:`mixture_weights`.

A section holds things no atlas has: bare slide where tissue is missing, a
fold, a bubble, a bright label. A fit that compares every pixel bends the
atlas toward them. The EM step of STalign and emlddmm models each pixel of
the fixed image instead as a mixture of three classes, by how well each
explains it: *matching* (the moving image, as the fit has it now, predicts
the pixel: a small residual), *background* (the pixel has the slide's
intensity) and *artifact* (it has some other intensity). Each pixel's
posterior probability of the matching class is a weight for any metric,
recomputed every few steps as the fit moves.

Nothing calls it unless the script does: a fit without it compares every
pixel it is given.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class _Mixture:
    """The numbers of the three-class mixture left at their defaults
    (STalign's).

    The classes' standard deviations stand in the ratio ``spreads``
    (matching, background, artifact): the matching class's is measured from
    the residual and the others follow it. ``priors`` are the classes'
    starting shares; the matching share never falls below ``matching_floor``
    nor any share below ``share_floor``; ``rounds`` EM rounds run per call;
    ``variance_floor`` keeps a perfect fit's variance above zero.
    """

    spreads: tuple[float, float, float] = (1.0, 2.0, 5.0)
    priors: tuple[float, float, float] = (0.9, 0.05, 0.05)
    matching_floor: float = 0.5
    share_floor: float = 1e-4
    rounds: int = 10
    variance_floor: float = 1e-12


MIXTURE = _Mixture()


@dataclass(frozen=True)
class MixtureWeights:
    """Each pixel's posterior probability of each class, ``(n, 1, H, W)``,
    summing to 1.

    ``matching`` is the weight a metric takes; ``artifact`` is zero when no
    artifact intensity was given.
    """

    matching: torch.Tensor
    background: torch.Tensor
    artifact: torch.Tensor


def border_intensity(fixed: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """``(n, C)``: the median of each fixed image's outermost *observed*
    pixels (those beside an unobserved pixel or the image's edge), per
    channel: the slide's intensity where the section does not fill its
    image (STalign's background)."""
    seen = (observed > 0).to(fixed.dtype)
    inner = -F.max_pool2d(F.pad(-seen, (1, 1, 1, 1)), 3, 1)
    edge = (seen - inner) > 0
    return torch.stack(
        [
            torch.stack([channel[rim[0]].median() for channel in image])
            if bool(rim.any())
            else image.new_zeros(image.shape[0])
            for image, rim in zip(fixed, edge, strict=True)
        ]
    )


def mixture_weights(
    residual: torch.Tensor,
    fixed: torch.Tensor,
    observed: torch.Tensor,
    *,
    background: torch.Tensor | float | None = None,
    artifact: torch.Tensor | float | None = None,
    spreads: tuple[float, float, float] = MIXTURE.spreads,
    priors: tuple[float, float, float] = MIXTURE.priors,
    matching_floor: float = MIXTURE.matching_floor,
    rounds: int = MIXTURE.rounds,
    variance: float | None = None,
) -> MixtureWeights:
    """Each pixel of the *fixed* image ``(n, C, H, W)`` weighed as matching,
    background or artifact from *residual* (the moving image as fitted, in
    the fixed image's intensity, minus the fixed image), over the *observed*
    pixels ``(n, 1, H, W)``.

    *background* and *artifact* are the two classes' intensity: a number,
    ``(n, C)``, or None: the background is then each image's
    :func:`border_intensity`, and there is no artifact class. *spreads*,
    *priors*, *matching_floor* and *rounds* are the mixture's (the module's
    defaults are STalign's). *variance* is the matching class's variance per
    channel when it is known; None measures it from the residual each round
    (the first over every observed pixel). The result holds no gradient."""
    with torch.no_grad():
        channels = residual.shape[1]
        seen = (observed > 0).to(residual.dtype)
        miss = residual.detach().square().sum(dim=1, keepdim=True)
        slide = border_intensity(fixed, observed) if background is None else background
        far = [_distance(fixed, slide), None if artifact is None else _distance(fixed, artifact)]
        ratio = [(spread / spreads[0]) ** 2 for spread in spreads[1:]]
        share = miss.new_tensor(priors).expand(miss.shape[0], 3)
        total = seen.sum(dim=(1, 2, 3)).clamp_min(1.0)
        matching = torch.ones_like(miss)
        posterior = torch.cat([matching, torch.zeros_like(miss), torch.zeros_like(miss)], dim=1)
        for _ in range(max(1, rounds)):
            if variance is None:
                held = matching * seen
                measured = (held * miss).sum(dim=(1, 2, 3)) / (channels * held.sum(dim=(1, 2, 3)))
            else:
                measured = miss.new_full((miss.shape[0],), float(variance))
            spread = measured.clamp_min(MIXTURE.variance_floor)[:, None, None, None]
            logs = [_log_share(share[:, 0], miss, spread, channels)]
            for index, distance in enumerate(far):
                if distance is None:
                    logs.append(torch.full_like(miss, -torch.inf))
                else:
                    logs.append(
                        _log_share(share[:, index + 1], distance, spread * ratio[index], channels)
                    )
            posterior = torch.softmax(torch.cat(logs, dim=1), dim=1)
            matching = posterior[:, :1]
            share = _shares(posterior, seen, total, matching_floor)
        return MixtureWeights(posterior[:, :1], posterior[:, 1:2], posterior[:, 2:3])


def _distance(fixed: torch.Tensor, intensity: torch.Tensor | float) -> torch.Tensor:
    """``(n, 1, H, W)``: each pixel's squared distance from a class's
    *intensity* (a number, or ``(n, C)``)."""
    level = torch.as_tensor(intensity, dtype=fixed.dtype, device=fixed.device)
    if level.dim() == 2:
        level = level[:, :, None, None]
    return (fixed - level).square().sum(dim=1, keepdim=True)


def _log_share(
    share: torch.Tensor, distance: torch.Tensor, variance: torch.Tensor, channels: int
) -> torch.Tensor:
    """A class's log likelihood of each pixel, its prior *share* ``(n,)``
    included: a Gaussian of *variance* per channel about the class."""
    prior = share.log()[:, None, None, None]
    return prior - distance / (2.0 * variance) - 0.5 * channels * variance.log()


def _shares(
    posterior: torch.Tensor, seen: torch.Tensor, total: torch.Tensor, matching_floor: float
) -> torch.Tensor:
    """``(n, 3)``: the classes' shares of the observed pixels, none under the
    floor, the matching share at least *matching_floor*."""
    share = (posterior * seen).sum(dim=(2, 3)) / total[:, None]
    share = share.clamp_min(MIXTURE.share_floor)
    share = share / share.sum(dim=1, keepdim=True)
    low = share[:, 0] < matching_floor
    rest = share[:, 1:] / share[:, 1:].sum(dim=1, keepdim=True) * (1.0 - matching_floor)
    floored = torch.cat([torch.full_like(share[:, :1], matching_floor), rest], dim=1)
    return torch.where(low[:, None], floored, share)
