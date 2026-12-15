"""The loss terms a stack fit is built from; each returns one value per section.

A script adds them with its own weights and steps with its own optimizer:

- :func:`outline`: tissue the atlas calls outside the brain, plus background
  the atlas calls brain, over the section's tissue; unobserved pixels (a crop
  edge, a cut medial edge) are in neither and count for nothing;
- :func:`correlation`: masked normalized cross-correlation of two images, at
  several blurs, optionally of their high-pass bands (the inner contrast,
  without the outline's);
- :func:`unexplained`: the share of the stain's variance a least-squares
  fit of one brightness per atlas class (``sample.classes``) leaves, so any
  stain whose regions differ in brightness scores without a model of how
  the stain looks;
- :func:`intensity_matched` and :func:`mean_squares`: the moving images in
  the fixed images' intensities (a closed-form gain and offset, or a
  polynomial) and the mean-squares metric between them, LDDMM's matching
  term;
- :func:`anchors`: the mean distance in millimetres of points to the regions
  they should lie in (``sampler`` distances), for "this point is in the
  hippocampus" rather than "this point is that point";
- :func:`folds`: how far a map folds or tears, from its Jacobian determinant
  against the one it started from.

All take ``(n, 1, H, W)`` images and masks (``StackImages``) except
:func:`anchors` and :func:`folds`, :func:`unexplained`'s classes
``(n, H, W, K)``, and :func:`intensity_matched` and :func:`mean_squares`, whose
images may hold several channels.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F


def _box(image: torch.Tensor, width: int) -> torch.Tensor:
    """*image* summed over a *width* square, zero beyond the edge."""
    pooled = F.avg_pool2d(image, width, 1, width // 2, count_include_pad=True)
    return pooled * float(width * width)


class _BoxMean(torch.autograd.Function):
    """The mean over a square, its gradient the same box sum: a sum over a
    centred odd square with zero padding is its own adjoint, so the backward
    pass runs the forward kernel instead of ``avg_pool2d``'s much slower
    backward one."""

    @staticmethod
    def forward(ctx: Any, image: torch.Tensor, width: int) -> torch.Tensor:
        count = _box(torch.ones_like(image[:1, :1]), width)
        ctx.save_for_backward(count)
        ctx.width = width
        return _box(image, width) / count

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor, None]:
        (count,) = ctx.saved_tensors
        return _box(grads[0] / count, ctx.width), None


def blur(image: torch.Tensor, width: int) -> torch.Tensor:
    """*image* ``(n, c, H, W)`` averaged over a *width* square (odd), the edge
    not counted."""
    if width <= 1:
        return image
    return cast(torch.Tensor, _BoxMean.apply(image, width))


def outline(inside: torch.Tensor, tissue: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
    """``(n,)``: tissue on atlas background plus background on atlas brain,
    each squared, over the section's tissue. *inside* is the sampler's
    ``inside`` at the section's pixels."""
    off = (tissue * (1.0 - inside).square()).sum(dim=(-1, -2, -3))
    over = (background * inside.square()).sum(dim=(-1, -2, -3))
    return (off + over) / tissue.sum(dim=(-1, -2, -3)).clamp_min(1.0)


class CorrelationReference:
    """One side of :func:`correlation` made once: the *section* image's
    centred, high-passed and blurred bands inside *weight*, so a loss that
    compares one section with many atlas readings (every step of a descent)
    computes the section's side a single time. :meth:`correlation` gives
    what :func:`correlation` gives for the same arguments."""

    def __init__(
        self,
        section: torch.Tensor,
        weight: torch.Tensor,
        *,
        blurs: Sequence[int] = (1, 5, 11),
        high_pass: int = 0,
    ) -> None:
        axes = (-1, -2, -3)
        self.weight = weight
        self.blurs = tuple(blurs)
        self.high_pass = high_pass
        self.weight_sum = weight.sum(dim=axes)
        self.total = self.weight_sum.clamp_min(1.0)
        self.kept_weight = (
            blur(weight, high_pass).clamp_min(0.1) if high_pass else torch.ones_like(weight)
        )
        band = self._band(section)
        self.weighted: list[torch.Tensor] = []
        self.weighted_sum: list[torch.Tensor] = []
        self.spread: list[torch.Tensor] = []
        for width in self.blurs:
            image = blur(band, width)
            mean = (image * weight).sum(dim=axes, keepdim=True) / self.total[:, None, None, None]
            centred = weight * (image - mean)
            self.weighted.append(centred)
            self.weighted_sum.append(centred.sum(dim=axes))
            self.spread.append((centred * (image - mean)).sum(dim=axes))

    def _band(self, image: torch.Tensor) -> torch.Tensor:
        if not self.high_pass:
            return image
        return image - blur(image * self.weight, self.high_pass) / self.kept_weight

    def correlation(self, atlas: torch.Tensor) -> torch.Tensor:
        """``(n,)``: :func:`correlation` of the section with *atlas*."""
        axes = (-1, -2, -3)
        band = self._band(atlas)
        scores = []
        for width, centred, centred_sum, spread in zip(
            self.blurs, self.weighted, self.weighted_sum, self.spread, strict=True
        ):
            image = blur(band, width)
            weighted = self.weight * image
            first = weighted.sum(dim=axes)
            second = (weighted * image).sum(dim=axes)
            mean = first / self.total
            cross = (centred * image).sum(dim=axes) - mean * centred_sum
            own = second - 2.0 * mean * first + mean.square() * self.weight_sum
            scores.append(cross / (spread * own).clamp_min(1e-8).sqrt())
        return torch.stack(scores).mean(dim=0)


def correlation(
    section: torch.Tensor,
    atlas: torch.Tensor,
    weight: torch.Tensor,
    *,
    blurs: Sequence[int] = (1, 5, 11),
    high_pass: int = 0,
) -> torch.Tensor:
    """``(n,)``: the mean, over *blurs*, of the masked normalized
    cross-correlation of *section* and *atlas* (``-1`` to ``1``; higher is
    better). With *high_pass* (a width), each image first loses its blur of
    that width, inside *weight*: the inner contrast is compared without the
    outline's. A loss that reads one section against many atlas images makes
    a :class:`CorrelationReference` once instead."""
    reference = CorrelationReference(section, weight, blurs=blurs, high_pass=high_pass)
    return reference.correlation(atlas)


@dataclass(frozen=True)
class _Explained:
    """``ridge`` keeps the least-squares system of :func:`unexplained` solvable
    when a class is absent from a section (its column all zero)."""

    ridge: float = 1e-3


EXPLAINED = _Explained()


def unexplained(
    stain: torch.Tensor,
    classes: torch.Tensor,
    weight: torch.Tensor,
    *,
    extra: Sequence[torch.Tensor] = (),
) -> torch.Tensor:
    """``(n,)``: the share of *stain*'s weighted variance (``0`` to ``1``;
    lower is better) left after fitting it, per section, as a weighted sum of
    the class shares *classes* ``(n, H, W, K)`` (``sample.classes`` at the
    section's pixels), the rest of the brain (one minus their sum) and *extra*
    images ``(n, 1, H, W)`` (an atlas template, say). The fit is closed form,
    so the score follows the placement's gradient."""
    n = stain.shape[0]
    shares = classes.reshape(n, -1, classes.shape[-1])
    rest = (1.0 - shares.sum(dim=-1, keepdim=True)).clamp_min(0.0)
    columns = [shares, rest] + [image.reshape(n, -1, 1) for image in extra]
    design = torch.cat(columns, dim=-1)
    root = weight.reshape(n, -1, 1).clamp_min(0.0).sqrt()
    target = stain.reshape(n, -1, 1) * root
    weighted = design * root
    gram = weighted.transpose(1, 2) @ weighted
    eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
    solved = torch.linalg.solve(gram + EXPLAINED.ridge * eye, weighted.transpose(1, 2) @ target)
    residual = target - weighted @ solved
    flat = weight.reshape(n, -1)
    total = flat.sum(dim=-1).clamp_min(1e-6)
    values = stain.reshape(n, -1)
    mean = (values * flat).sum(dim=-1, keepdim=True) / total[:, None]
    spread = ((values - mean).square() * flat).sum(dim=-1).clamp_min(1e-12)
    return residual.square().sum(dim=(-1, -2)) / spread


@dataclass(frozen=True)
class _Matched:
    """``ridge`` keeps the least-squares system of :func:`intensity_matched`
    solvable where a moving image is flat inside the weight."""

    ridge: float = 1e-6


MATCHED = _Matched()


def intensity_matched(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    weight: torch.Tensor,
    *,
    order: int = 1,
    ridge: float | Callable[[torch.Tensor], torch.Tensor] | None = None,
    hold_map: bool = False,
) -> torch.Tensor:
    """``(n, C, H, W)``: the *moving* images ``(n, K, H, W)`` (the atlas,
    resampled onto the sections) in the intensities of *fixed*
    ``(n, C, H, W)`` (the sections): per section and channel, the weighted
    least-squares sum of a constant and the moving images' powers up to
    *order* (LDDMM's contrast map; 1 is a gain and an offset). The fit is
    closed form, so the result follows the transform's gradient;
    ``mean_squares`` compares it with the fixed images. *ridge* is added to
    the least-squares system as it is (STalign's 0.1), or a callable of the
    systems ``(n, k, k)`` gives each its own (``(n, 1, 1)``, or ``(n, k, k)``
    whose diagonal is added); None adds a millionth of its mean diagonal.
    *hold_map* takes no gradient through the map's coefficients (STalign's),
    only through the moving images."""
    n = moving.shape[0]
    flat = moving.reshape(n, moving.shape[1], -1).transpose(1, 2)
    columns = [torch.ones_like(flat[..., :1])] + [flat**power for power in range(1, order + 1)]
    design = torch.cat(columns, dim=-1)
    root = weight.reshape(n, -1, 1).clamp_min(0.0).sqrt()
    target = fixed.reshape(n, fixed.shape[1], -1).transpose(1, 2) * root
    weighted = design * root
    gram = weighted.transpose(1, 2) @ weighted
    if ridge is None:
        added = MATCHED.ridge * gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-12)
        added = added[:, None, None]
    elif callable(ridge):
        added = ridge(gram)
    else:
        added = gram.new_tensor(float(ridge))
    eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
    solved = torch.linalg.solve(gram + added * eye, weighted.transpose(1, 2) @ target)
    if hold_map:
        solved = solved.detach()
    return (design @ solved).transpose(1, 2).reshape(fixed.shape)


def mean_squares(moving: torch.Tensor, fixed: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``(n,)``: the weighted mean squared difference of *moving* and
    *fixed* ``(n, C, H, W)``, summed over the channels (lower is better):
    the mean-squares metric, LDDMM's matching term with
    ``intensity_matched`` as *moving* and, for the EM variant,
    ``mixture_weights(...).matching`` in *weight*."""
    held = weight.clamp_min(0.0)
    squared = (moving - fixed).square().sum(dim=1, keepdim=True)
    return (squared * held).sum(dim=(1, 2, 3)) / held.sum(dim=(1, 2, 3)).clamp_min(1e-6)


def anchors(distance_mm: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """``(n,)``: the mean distance of each section's anchor points to the
    region each should lie in. *distance_mm* ``(n, k)`` is
    ``sampler(points).distance(region)`` at the points; *weight* ``(n, k)``
    leaves out a section's unused slots (0)."""
    held = torch.ones_like(distance_mm) if weight is None else weight
    return (distance_mm * held).sum(dim=-1) / held.sum(dim=-1).clamp_min(1.0)


def _determinant(xy: torch.Tensor) -> torch.Tensor:
    across = xy[:, :-1, 1:] - xy[:, :-1, :-1]
    down = xy[:, 1:, :-1] - xy[:, :-1, :-1]
    return across[..., 0] * down[..., 1] - across[..., 1] * down[..., 0]


def folds(
    xy: torch.Tensor,
    start: torch.Tensor,
    *,
    shrink: float = 0.45,
    grow: float = 2.1,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """``(n,)``: how far the map *xy* ``(n, H, W, 2)`` folds or tears against
    *start* (the linear map it bends): the squared amount the area ratio of
    each pixel falls below *shrink* or rises above *grow*. 0 for a map that
    neither folds nor tears; a folded pixel (ratio below 0) costs most.
    *start* may be mirrored (a negative area); with *weight* ``(n, 1, H, W)``
    a pixel counts only where it and its right and lower neighbours are
    held, so a stack's padding is left out."""
    linear = _determinant(start).detach()
    mirrored = torch.where(linear < 0, -torch.ones_like(linear), torch.ones_like(linear))
    ratio = _determinant(xy) / (mirrored * linear.abs().clamp_min(1e-6))
    cost = F.relu(shrink - ratio).square() + F.relu(ratio - grow).square()
    if weight is None:
        return cost.mean(dim=(-1, -2))
    held = weight[:, 0, :-1, :-1] * weight[:, 0, :-1, 1:] * weight[:, 0, 1:, :-1]
    return (cost * held).sum(dim=(-1, -2)) / held.sum(dim=(-1, -2)).clamp_min(1.0)
