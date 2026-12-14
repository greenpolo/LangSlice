"""Which pixels of a section the atlas can explain: :func:`sort_pixels`.

A section holds things no atlas has: bare slide where tissue is missing, a
fold, a bubble, a bright label. A fit that compares every pixel bends the
atlas toward them. The EM step of STalign and emlddmm sorts each pixel
instead into three classes by how well each explains it: *match* (the atlas,
as the fit has it now, predicts the pixel: a small residual), *background*
(the pixel has the slide's brightness) and *artifact* (it has some other
brightness). The share of each pixel that is match is a weight for any loss,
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

    The classes' spreads stand in the ratio ``spreads`` (match, background,
    artifact): the match spread is measured from the residual and the others
    follow it. ``priors`` are the classes' starting shares; the match share
    never falls below ``match_floor`` nor any share below ``share_floor``;
    ``rounds`` EM rounds run per call; ``variance_floor`` keeps a perfect
    match's spread above zero.
    """

    spreads: tuple[float, float, float] = (1.0, 2.0, 5.0)
    priors: tuple[float, float, float] = (0.9, 0.05, 0.05)
    match_floor: float = 0.5
    share_floor: float = 1e-4
    rounds: int = 10
    variance_floor: float = 1e-12


MIXTURE = _Mixture()


@dataclass(frozen=True)
class PixelSorting:
    """Each pixel's share of each class, ``(n, 1, H, W)``, summing to 1.

    ``match`` is the weight a loss takes; ``artifact`` is zero when no
    artifact brightness was given.
    """

    match: torch.Tensor
    background: torch.Tensor
    artifact: torch.Tensor


def border_brightness(section: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """``(n, C)``: the median of each section's outermost *observed* pixels,
    per channel: the slide's brightness where the section does not fill its
    image (STalign's background)."""
    seen = (observed > 0).to(section.dtype)
    inner = -F.max_pool2d(-seen, 3, 1, 1)
    edge = (seen - inner) > 0
    return torch.stack(
        [
            torch.stack([channel[rim[0]].median() for channel in image])
            if bool(rim.any())
            else image.new_zeros(image.shape[0])
            for image, rim in zip(section, edge, strict=True)
        ]
    )


def sort_pixels(
    residual: torch.Tensor,
    section: torch.Tensor,
    observed: torch.Tensor,
    *,
    background: torch.Tensor | float | None = None,
    artifact: torch.Tensor | float | None = None,
    spreads: tuple[float, float, float] = MIXTURE.spreads,
    priors: tuple[float, float, float] = MIXTURE.priors,
    match_floor: float = MIXTURE.match_floor,
    rounds: int = MIXTURE.rounds,
) -> PixelSorting:
    """Sort each pixel of *section* ``(n, C, H, W)`` into match, background
    and artifact from *residual* (the atlas as fitted, in the section's
    brightness, minus the section), over the *observed* pixels
    ``(n, 1, H, W)``.

    *background* and *artifact* are the two classes' brightness: a number,
    ``(n, C)``, or None: the background is then each section's
    :func:`border_brightness`, and there is no artifact class. *spreads*,
    *priors*, *match_floor* and *rounds* are the mixture's (the module's
    defaults are STalign's). The result holds no gradient."""
    with torch.no_grad():
        channels = residual.shape[1]
        seen = (observed > 0).to(residual.dtype)
        miss = residual.detach().square().sum(dim=1, keepdim=True)
        slide = border_brightness(section, observed) if background is None else background
        far = [
            _distance(section, slide),
            None if artifact is None else _distance(section, artifact),
        ]
        ratio = [(spread / spreads[0]) ** 2 for spread in spreads[1:]]
        share = miss.new_tensor(priors).expand(miss.shape[0], 3)
        total = seen.sum(dim=(1, 2, 3)).clamp_min(1.0)
        match = torch.ones_like(miss)
        sorted_shares = torch.cat([match, torch.zeros_like(miss), torch.zeros_like(miss)], dim=1)
        for _ in range(max(1, rounds)):
            held = match * seen
            variance = (held * miss).sum(dim=(1, 2, 3)) / (channels * held.sum(dim=(1, 2, 3)))
            variance = variance.clamp_min(MIXTURE.variance_floor)[:, None, None, None]
            logs = [_log_share(share[:, 0], miss, variance, channels)]
            for index, distance in enumerate(far):
                if distance is None:
                    logs.append(torch.full_like(miss, -torch.inf))
                else:
                    logs.append(
                        _log_share(share[:, index + 1], distance, variance * ratio[index], channels)
                    )
            sorted_shares = torch.softmax(torch.cat(logs, dim=1), dim=1)
            match = sorted_shares[:, :1]
            share = _shares(sorted_shares, seen, total, match_floor)
        return PixelSorting(sorted_shares[:, :1], sorted_shares[:, 1:2], sorted_shares[:, 2:3])


def _distance(section: torch.Tensor, brightness: torch.Tensor | float) -> torch.Tensor:
    """``(n, 1, H, W)``: each pixel's squared distance from a class's
    *brightness* (a number, or ``(n, C)``)."""
    level = torch.as_tensor(brightness, dtype=section.dtype, device=section.device)
    if level.dim() == 2:
        level = level[:, :, None, None]
    return (section - level).square().sum(dim=1, keepdim=True)


def _log_share(
    share: torch.Tensor, distance: torch.Tensor, variance: torch.Tensor, channels: int
) -> torch.Tensor:
    """A class's log likelihood of each pixel, its prior *share* ``(n,)``
    included: a Gaussian of *variance* per channel about the class."""
    prior = share.log()[:, None, None, None]
    return prior - distance / (2.0 * variance) - 0.5 * channels * variance.log()


def _shares(
    sorted_shares: torch.Tensor, seen: torch.Tensor, total: torch.Tensor, match_floor: float
) -> torch.Tensor:
    """``(n, 3)``: the classes' shares of the observed pixels, none under the
    floor, the match share at least *match_floor*."""
    share = (sorted_shares * seen).sum(dim=(2, 3)) / total[:, None]
    share = share.clamp_min(MIXTURE.share_floor)
    share = share / share.sum(dim=1, keepdim=True)
    low = share[:, 0] < match_floor
    rest = share[:, 1:] / share[:, 1:].sum(dim=1, keepdim=True) * (1.0 - match_floor)
    floored = torch.cat([torch.full_like(share[:, :1], match_floor), rest], dim=1)
    return torch.where(low[:, None], floored, share)
