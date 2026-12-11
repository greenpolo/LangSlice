"""Every section fitted at many candidate planes at once: :func:`fit_at_planes`.

Where a section was cut is found by trying planes: for each section and each
candidate ``(position, pitch, yaw)`` the section's in-plane map is fitted
there, and the loss it reaches says how well that plane explains the
section. :func:`fit_at_planes` runs every (section, candidate) pair as one
batched gradient descent on the GPU (or the CPU) and returns the losses and
maps as :class:`CandidateFits`, nothing written: which candidate to keep, how
to combine the stack's sections and which angles to try are the script's.

The in-plane map of a pair is the section's current one followed by a move
about the tissue's centre: a rotation, a scale, a stretch along one axis
against the other, an optional shear, and a shift, starting with the tissue's
centre on the centre of the brain's cut at that plane. The default loss is
:func:`default_loss` (the outline, the inner contrast against the atlas
template); any function of the same arguments replaces it, such as one built
on :func:`~langslice.engines.stackfit.losses.unexplained` with a sampler made
with ``classes=``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from langslice.engines.stackfit import losses
from langslice.engines.stackfit.geometry import PlaneFrame, plane_to_um
from langslice.engines.stackfit.images import StackImages
from langslice.library.proposal import Proposal
from langslice.library.sampler import AtlasSample, AtlasSampler
from langslice.library.section import Section
from langslice.runtime.gpu import GIB_PER_GPU_FIT, gpu_turn


@dataclass(frozen=True)
class PairImages:
    """The images of a batch of (section, candidate) pairs, each ``(m, 1, H, W)``:
    what a loss of :func:`fit_at_planes` reads beside the atlas sample."""

    stain: torch.Tensor
    tissue: torch.Tensor
    background: torch.Tensor
    valid: torch.Tensor


Loss = Callable[[AtlasSample, PairImages], torch.Tensor]


@dataclass(frozen=True)
class SearchSettings:
    """The descent of :func:`fit_at_planes`: *iterations* Adam steps at
    *rate_shift_px* (fit pixels) for the shift and *rate_shape* for the
    rotation (radians), log scale, stretch and shear; *keep_shape* weighs each
    of those squared, so a section does not shrink or stretch onto a plane
    it does not belong to; *centre_step_px* is the native-pixel step of the
    grid the brain's centre at a plane is measured on. A batch takes as many
    pairs as fit in one GPU fit's share of memory
    (:data:`~langslice.runtime.gpu.GIB_PER_GPU_FIT`) at *bytes_per_pair_pixel*
    (measured: the default loss at 120 iterations peaks near 140 bytes per
    pixel of a pair), at most *max_pairs_per_batch*."""

    iterations: int = 120
    rate_shift_px: float = 1.5
    rate_shape: float = 0.02
    keep_shape: float = 3.0
    centre_step_px: int = 4
    template_weight: float = 0.3
    bytes_per_pair_pixel: int = 160
    max_pairs_per_batch: int = 4096


SEARCH = SearchSettings()


def default_loss(sample: AtlasSample, images: PairImages) -> torch.Tensor:
    """``(m,)``: :func:`~losses.outline` plus ``template_weight`` times one
    minus the high-passed :func:`~losses.correlation` of the stain with the
    atlas template inside the tissue. Needs a sampler made with
    ``images=("template",)``."""
    inside = sample.inside[:, None]
    template = sample["template"][:, None]
    weight = images.tissue * images.valid
    outline = losses.outline(inside, images.tissue, images.background)
    contrast = losses.correlation(images.stain, template, weight, blurs=(1, 3), high_pass=9)
    return outline + SEARCH.template_weight * (1.0 - contrast)


@dataclass
class CandidateFits:
    """What :func:`fit_at_planes` found, for ``n`` sections and ``D``
    candidates each.

    Attributes
    ----------
    sections
        The sections, in the order given.
    loss
        ``(n, D)``: the loss each pair reached (lower is better).
    positions_mm, pitch_deg, yaw_deg
        ``(n, D)``: the candidate planes.
    linear
        ``(n, D, 2, 3)``: each pair's fitted map from fit-grid pixels to native
        atlas pixels at its plane.
    """

    sections: list[Section]
    loss: np.ndarray
    positions_mm: np.ndarray
    pitch_deg: np.ndarray
    yaw_deg: np.ndarray
    linear: np.ndarray

    def best(self) -> np.ndarray:
        """``(n,)``: each section's candidate with the lowest loss."""
        return np.asarray(self.loss.argmin(axis=1))

    def proposals(self, choice: Sequence[int] | None = None, *, note: str = "") -> list[Proposal]:
        """Each section's position and in-plane transform at candidate
        ``choice[i]`` (default :meth:`best`), the transform held at its plane:
        write them with ``job.write(fits.proposals(choice), angles=...)``
        where the angles are the chosen candidates' (one pitch and yaw for the
        stack)."""
        picked = self.best() if choice is None else np.asarray(choice, dtype=np.int64)
        label = note or "candidate-plane fit"
        made: list[Proposal] = []
        for i, (section, k) in enumerate(zip(self.sections, picked, strict=True)):
            position = float(self.positions_mm[i, k])
            angles = (float(self.pitch_deg[i, k]), float(self.yaw_deg[i, k]))
            made.append(section.placed_at(position))
            made.append(
                section.transform_from(
                    self.linear[i, k], note=label, position_mm=position, angles=angles
                )
            )
        return made


def _grid(values: Any, n: int, device: Any) -> torch.Tensor:
    """*values* (a number, ``(D,)`` or ``(n, D)``) as an ``(n, D)`` float tensor."""
    held = torch.as_tensor(np.asarray(values, dtype=np.float32), device=device)
    if held.ndim == 0:
        held = held[None, None]
    if held.ndim == 1:
        held = held[None, :]
    return held.expand(n, held.shape[1]) if held.shape[0] == 1 else held


def _brain_centres(frame: PlaneFrame, sampler: AtlasSampler, to_um: torch.Tensor) -> torch.Tensor:
    """``(m, 2)``: the centre of the brain's cut, native pixels, at each plane."""
    rows, cols = frame.shape[frame.row], frame.shape[frame.col]
    height, width = (cols, rows) if frame.transposed else (rows, cols)
    step = SEARCH.centre_step_px
    y, x = torch.meshgrid(
        torch.arange(0, height, step, device=to_um.device, dtype=to_um.dtype),
        torch.arange(0, width, step, device=to_um.device, dtype=to_um.dtype),
        indexing="ij",
    )
    xy = torch.stack([x.reshape(-1), y.reshape(-1)], dim=-1)
    points = xy @ to_um[:, :, :2].transpose(1, 2) + to_um[:, None, :, 2]
    inside = sampler(points).inside
    mass = inside.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return (inside[..., None] * xy).sum(dim=1) / mass


def fit_at_planes(
    sections: Sequence[Section],
    images: StackImages,
    sampler: AtlasSampler,
    *,
    positions_mm: Any,
    pitch_deg: Any = 0.0,
    yaw_deg: Any = 0.0,
    loss: Loss = default_loss,
    shear: bool = False,
    pairs_per_batch: int | None = None,
    iterations: int = SEARCH.iterations,
) -> CandidateFits:
    """Fit every section of *sections* (read as *images*, in the same order) at
    every candidate plane, on *sampler*'s device (module text).

    Parameters
    ----------
    positions_mm, pitch_deg, yaw_deg
        The candidates: each a number, ``(D,)`` (the same for every section) or
        ``(n, D)`` (each section its own), broadcast together.
    loss
        ``loss(sample, pair_images) -> (m,)`` for a batch of ``m`` pairs; the
        sample is read at the pairs' pixels, shaped ``(m, H, W)``.
    shear
        Also fit a shear (an affine instead of a stretched similarity).
    pairs_per_batch
        How many pairs one descent runs at once; None fits as many as one
        GPU fit's share of memory holds (:class:`SearchSettings`).
    """
    device = sampler.device
    n = len(sections)
    frame = PlaneFrame.of(sections[0].plane.atlas, sections[0].plane.plane)
    position = _grid(positions_mm, n, device)
    candidates = position.shape[1]
    pitch = _grid(pitch_deg, n, device).expand(n, candidates)
    yaw = _grid(yaw_deg, n, device).expand(n, candidates)
    held = torch.as_tensor(
        np.stack([section.fit_to_native for section in sections]), dtype=torch.float32
    ).to(device)
    fit_xy = images.fit_xy.to(device)
    tissue = images.tissue.to(device)
    centres = (tissue[:, 0, ..., None] * fit_xy).sum(dim=(1, 2)) / tissue.sum(dim=(1, 2, 3))[
        :, None
    ].clamp_min(1e-6)
    pairs = [(i, k) for i in range(n) for k in range(candidates)]
    if pairs_per_batch is None:
        pixels = int(images.stain.shape[-1]) * int(images.stain.shape[-2])
        budget = GIB_PER_GPU_FIT * 2**30
        pairs_per_batch = int(budget // max(1, pixels * SEARCH.bytes_per_pair_pixel))
        pairs_per_batch = max(1, min(SEARCH.max_pairs_per_batch, pairs_per_batch))
    out_loss = np.zeros((n, candidates), np.float64)
    out_linear = np.zeros((n, candidates, 2, 3), np.float64)
    with gpu_turn(device):
        for start in range(0, len(pairs), pairs_per_batch):
            batch = pairs[start : start + pairs_per_batch]
            rows = torch.as_tensor([i for i, _ in batch], device=device)
            cols = torch.as_tensor([k for _, k in batch], device=device)
            fitted, reached = _descend(
                frame,
                sampler,
                images,
                held[rows],
                centres[rows],
                rows,
                (position[rows, cols], pitch[rows, cols], yaw[rows, cols]),
                loss,
                shear,
                iterations,
            )
            for (i, k), matrix, value in zip(batch, fitted, reached, strict=True):
                out_linear[i, k] = matrix
                out_loss[i, k] = value
    return CandidateFits(
        sections=list(sections),
        loss=out_loss,
        positions_mm=position.cpu().numpy().astype(np.float64),
        pitch_deg=pitch.cpu().numpy().astype(np.float64),
        yaw_deg=yaw.cpu().numpy().astype(np.float64),
        linear=out_linear,
    )


def _descend(
    frame: PlaneFrame,
    sampler: AtlasSampler,
    images: StackImages,
    held: torch.Tensor,
    centre: torch.Tensor,
    rows: torch.Tensor,
    plane: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    loss: Loss,
    shear: bool,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray]:
    """``(m, 2, 3)`` fitted maps and ``(m,)`` losses of one batch of pairs."""
    device = sampler.device
    m = int(rows.shape[0])
    to_um = plane_to_um(frame, *plane)
    pair = PairImages(
        stain=images.stain.to(device)[rows],
        tissue=images.tissue.to(device)[rows],
        background=images.background.to(device)[rows],
        valid=images.valid.to(device)[rows],
    )
    fit_xy = images.fit_xy.to(device)[rows]
    height, width = int(fit_xy.shape[1]), int(fit_xy.shape[2])
    matrix, offset = held[:, :, :2], held[:, :, 2]
    with torch.no_grad():
        brain = _brain_centres(frame, sampler, to_um)
        start = torch.linalg.solve(matrix, (brain - offset)[..., None])[..., 0] - centre
    turn = torch.zeros(m, device=device, requires_grad=True)
    scale = torch.zeros(m, device=device, requires_grad=True)
    stretch = torch.zeros(m, device=device, requires_grad=True)
    skew = torch.zeros(m, device=device, requires_grad=shear)
    shift = start.clone().requires_grad_(True)
    shape_parts = [turn, scale, stretch] + ([skew] if shear else [])
    optimizer = torch.optim.Adam(
        [
            {"params": shape_parts, "lr": SEARCH.rate_shape},
            {"params": [shift], "lr": SEARCH.rate_shift_px},
        ]
    )
    relative = (fit_xy - centre[:, None, None, :]).reshape(m, -1, 2)
    value = torch.zeros(m, device=device)
    move = torch.zeros(m, 2, 2, device=device)
    for step in range(iterations + 1):
        move = _move(turn, scale, stretch, skew)
        moved = relative @ move.transpose(1, 2) + (centre + shift)[:, None, :]
        native = moved @ matrix.transpose(1, 2) + offset[:, None, :]
        points = native @ to_um[:, :, :2].transpose(1, 2) + to_um[:, None, :, 2]
        sample = _reshaped(sampler(points), m, height, width)
        keep = SEARCH.keep_shape * sum(part.square() for part in shape_parts)
        value = loss(sample, pair) + keep
        if step == iterations:
            break
        optimizer.zero_grad()
        value.sum().backward()
        optimizer.step()
    with torch.no_grad():
        in_fit = torch.cat(
            [move, (centre + shift - (move @ centre[..., None])[..., 0])[..., None]], -1
        )
        bottom = torch.tensor([0.0, 0.0, 1.0], device=device).expand(m, 1, 3)
        square = torch.cat([in_fit, bottom], dim=1)
        fitted = held @ square
    return fitted.cpu().numpy().astype(np.float64), value.detach().cpu().numpy()


def _move(
    turn: torch.Tensor, scale: torch.Tensor, stretch: torch.Tensor, skew: torch.Tensor
) -> torch.Tensor:
    """``(m, 2, 2)``: rotation times scale, stretch and shear."""
    cos, sin = torch.cos(turn), torch.sin(turn)
    rotation = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
    across, down = torch.exp(scale + stretch), torch.exp(scale - stretch)
    zero = torch.zeros_like(scale)
    shape = torch.stack([torch.stack([across, skew * down], -1), torch.stack([zero, down], -1)], -2)
    return rotation @ shape


def _reshaped(sample: AtlasSample, m: int, height: int, width: int) -> AtlasSample:
    """*sample* read at ``(m, H*W)`` points, every channel as ``(m, H, W)``."""

    def grid(value: torch.Tensor) -> torch.Tensor:
        return value.reshape(m, height, width, *value.shape[2:])

    return AtlasSample(
        images={name: grid(value) for name, value in sample.images.items()},
        inside=grid(sample.inside),
        distances={name: grid(value) for name, value in sample.distances.items()},
        classes=None if sample.classes is None else grid(sample.classes),
    )


def ordered_choice(
    cost: Any,
    positions_mm: Any,
    *,
    spacing_mm: float | None = None,
    spacing_weight: float = 1.0,
    descending: bool = False,
) -> np.ndarray:
    """``(n,)``: one candidate per section, in cutting order, at the least
    total cost: each section's ``cost[i, k]`` (``(n, D)``, such as
    :attr:`CandidateFits.loss`) plus, with *spacing_mm*, *spacing_weight*
    times the squared relative error of each step from that spacing
    (``((p_i - p_{i-1} - s) / s)^2``). Positions (``(D,)`` or ``(n, D)``)
    rise along the sections (fall with *descending*); a pair of candidates
    that breaks the order is never taken. Exact (dynamic programming over all
    candidates). Whether the sections are in cutting order, and their spacing,
    are the caller's to know."""
    table = np.asarray(cost, dtype=np.float64)
    n, count = table.shape
    places = np.broadcast_to(np.asarray(positions_mm, dtype=np.float64), (n, count))
    sign = -1.0 if descending else 1.0
    total = table[0].copy()
    back = np.zeros((n, count), dtype=np.int64)
    for i in range(1, n):
        step = sign * (places[i][None, :] - places[i - 1][:, None])
        joined = np.where(step > 0, total[:, None], np.inf)
        if spacing_mm is not None:
            joined = joined + spacing_weight * np.square((step - spacing_mm) / spacing_mm)
        back[i] = np.argmin(joined, axis=0)
        total = joined[back[i], np.arange(count)] + table[i]
    if not np.isfinite(total).any():
        raise ValueError("no candidates put the sections in order")
    chosen = np.zeros(n, dtype=np.int64)
    chosen[-1] = int(np.argmin(total))
    for i in range(n - 1, 0, -1):
        chosen[i - 1] = back[i, chosen[i]]
    return chosen
