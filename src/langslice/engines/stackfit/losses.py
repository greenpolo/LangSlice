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
- :func:`anchors`: the mean distance in millimetres of points to the regions
  they should lie in (``sampler`` distances), for "this point is in the
  hippocampus" rather than "this point is that point";
- :func:`folds`: how far a map folds or tears, from its Jacobian determinant
  against the one it started from.

All take ``(n, 1, H, W)`` images and masks (``StackImages``) except
:func:`anchors` and :func:`folds`, and :func:`unexplained`'s classes
``(n, H, W, K)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def blur(image: torch.Tensor, width: int) -> torch.Tensor:
    """*image* ``(n, c, H, W)`` averaged over a *width* square (odd), the edge
    not counted."""
    if width <= 1:
        return image
    return F.avg_pool2d(image, width, 1, width // 2, count_include_pad=False)


def outline(inside: torch.Tensor, tissue: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
    """``(n,)``: tissue on atlas background plus background on atlas brain,
    each squared, over the section's tissue. *inside* is the sampler's
    ``inside`` at the section's pixels."""
    off = (tissue * (1.0 - inside).square()).sum(dim=(-1, -2, -3))
    over = (background * inside.square()).sum(dim=(-1, -2, -3))
    return (off + over) / tissue.sum(dim=(-1, -2, -3)).clamp_min(1.0)


def _ncc(a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    axes = (-1, -2, -3)
    total = weight.sum(dim=axes, keepdim=True).clamp_min(1.0)
    da = a - (a * weight).sum(dim=axes, keepdim=True) / total
    db = b - (b * weight).sum(dim=axes, keepdim=True) / total
    cross = (weight * da * db).sum(dim=axes)
    spread = (weight * da.square()).sum(dim=axes) * (weight * db.square()).sum(dim=axes)
    return cross / spread.clamp_min(1e-8).sqrt()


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
    outline's."""
    if high_pass:
        section = section - blur(section * weight, high_pass) / blur(weight, high_pass).clamp_min(
            0.1
        )
        atlas = atlas - blur(atlas * weight, high_pass) / blur(weight, high_pass).clamp_min(0.1)
    scores = [_ncc(blur(section, w), blur(atlas, w), weight) for w in blurs]
    return torch.stack(scores).mean(dim=0)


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
    neither folds nor tears; a folded pixel (ratio below 0) costs most."""
    ratio = _determinant(xy) / _determinant(start).detach().clamp_min(1e-6)
    cost = F.relu(shrink - ratio).square() + F.relu(ratio - grow).square()
    if weight is None:
        return cost.mean(dim=(-1, -2))
    held = weight[:, 0, :-1, :-1]
    return (cost * held).sum(dim=(-1, -2)) / held.sum(dim=(-1, -2)).clamp_min(1.0)
