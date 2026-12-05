"""Score many atlas planes for one section at once: the plane search an agent builds on.

For each candidate plane (a position along the slicing axis and two cutting
angles) and each starting pose of the section on it, an affine map from the
section's fit grid to the plane is refined by gradient ascent on the mutual
information between the section's image and the atlas image sampled on that
plane, all candidates and starts in one batch on the GPU (or the CPU). Each
candidate keeps its best start; its score is the mutual information reached,
less the penalties that keep the map near a plain rotation and scale.

A plane's score compares it with the other planes of the same section. Mutual
information against an atlas image of another modality can prefer a plane a
few tenths of a millimetre off (on rat 902 against the Waxholm MRI template,
mid-stack sections scored best 0.3 to 1 mm too dorsal), so a script checks
the plane it keeps by looking.

Units: section points are fit-grid pixels; a map is 2x3, fit-grid pixels to
native atlas-plane pixels; a plane is given by its ``native_to_um``, 3x3 from
native-plane pixels to atlas micrometres; the volume is indexed by atlas
micrometres over its resolution.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class SearchSettings:
    """How hard each candidate is fitted.

    ``bins`` soft histogram bins per image for the mutual information.
    ``first_steps`` refine every start of every candidate; after them each
    candidate keeps its best start for ``final_steps`` more, at half the
    rate. ``learning_rate`` is the linear part's step; the translation's is
    three times that in millimetres. The penalties hold the linear part near a
    rotation at the section's own size, whatever the start: ``shear_weight``
    on the squared cosine between its two axes, ``anisotropy_weight`` on the
    squared log ratio of their lengths,
    ``scale_weight`` on how far its overall scale (log) lies from the
    reference scale :func:`search` is given, the section's calibrated size:
    a section that may shrink or grow freely fits a plane whose brain is
    another size, and the depth goes wrong. ``batch_elements``
    caps one batch's soft histogram (candidate-start pairs times points times
    bins), so a batch stays well inside GPU memory: past it the GPU spills into
    system memory and a call takes minutes instead of seconds.
    """

    bins: int = 32
    first_steps: int = 60
    final_steps: int = 100
    learning_rate: float = 0.01
    shear_weight: float = 20.0
    anisotropy_weight: float = 10.0
    scale_weight: float = 30.0
    batch_elements: int = 150_000_000


@dataclass(frozen=True)
class SectionPoints:
    """The section as the search reads it: points on the fit grid and their
    image values scaled to 0..1. Every point of the grid counts, background
    included: the slide's background matches the empty atlas around the brain,
    and no tissue mask has to be trusted."""

    xy_px: npt.NDArray[np.float64]
    values: npt.NDArray[np.float32]
    weights: npt.NDArray[np.float32]


@dataclass(frozen=True)
class Scored:
    """The search's answer, one row per candidate plane in the order given:
    its score, the mutual information alone, the refined map (2x3, fit grid to
    native plane pixels) and which start it came from."""

    scores: npt.NDArray[np.float64]
    information: npt.NDArray[np.float64]
    maps: npt.NDArray[np.float64]
    starts: npt.NDArray[np.int64]


def section_points(
    image: npt.NDArray[np.float32], *, fit_px_um: float, step_um: float
) -> SectionPoints:
    """The points the search reads: the fit-grid *image* (one channel) sampled
    every *step_um*, its values scaled to its 1st..99th percentile."""
    stride = max(1, round(step_um / fit_px_um))
    grid_y, grid_x = np.mgrid[0 : image.shape[0] : stride, 0 : image.shape[1] : stride]
    values = image[::stride, ::stride].astype(np.float32)
    low, high = np.percentile(values, [1, 99])
    scaled = np.clip((values - float(low)) / max(float(high - low), 1e-6), 0.0, 1.0)
    xy = np.stack([grid_x.ravel(), grid_y.ravel()], axis=1).astype(np.float64)
    return SectionPoints(
        xy_px=xy,
        values=scaled.ravel().astype(np.float32),
        weights=np.ones(xy.shape[0], dtype=np.float32),
    )


def search(
    points: SectionPoints,
    planes_native_to_um: Sequence[npt.NDArray[np.float64]],
    volume: npt.NDArray[np.float32],
    resolution_um: Sequence[float],
    starts: Sequence[npt.NDArray[np.float64]],
    *,
    native_px_um: float,
    reference_scale: float,
    device: str,
    settings: SearchSettings | None = None,
) -> Scored:
    """Score every plane of *planes_native_to_um* from every map of *starts*
    (see the module text). *volume* is the atlas image, scaled 0..1, in its
    own axis order, indexed by micrometres over *resolution_um*; *native_px_um*
    is the size of a native plane pixel; *reference_scale* the scale (native
    pixels per fit-grid pixel) the section's calibrated size gives."""
    import torch

    chosen = settings or SearchSettings()
    target = torch.device(device)
    held = torch.as_tensor(np.ascontiguousarray(volume), dtype=torch.float32, device=target)
    held = held[None, None]
    shape = torch.tensor(volume.shape, dtype=torch.float32, device=target)
    resolution = torch.tensor(list(resolution_um), dtype=torch.float32, device=target)
    xy = torch.as_tensor(points.xy_px, dtype=torch.float32, device=target)
    homogeneous = torch.cat([xy, torch.ones_like(xy[:, :1])], dim=1)
    values = torch.as_tensor(points.values, device=target)
    weights = torch.as_tensor(points.weights, device=target)
    first = np.stack([np.asarray(start, dtype=np.float64).reshape(2, 3) for start in starts])
    planes = np.stack([np.asarray(plane, dtype=np.float64) for plane in planes_native_to_um])
    count, start_count = len(planes), len(first)
    pairs = max(1, chosen.batch_elements // (len(points.values) * chosen.bins))
    per_batch = max(1, pairs // start_count)
    scores = np.empty(count)
    information = np.empty(count)
    maps = np.empty((count, 2, 3))
    best_start = np.empty(count, dtype=np.int64)
    for begin in range(0, count, per_batch):
        stop = min(count, begin + per_batch)
        block = _search_block(
            planes[begin:stop],
            first,
            held,
            shape,
            resolution,
            homogeneous,
            values,
            weights,
            native_px_um,
            reference_scale,
            chosen,
        )
        scores[begin:stop], information[begin:stop] = block[0], block[1]
        maps[begin:stop], best_start[begin:stop] = block[2], block[3]
    return Scored(scores=scores, information=information, maps=maps, starts=best_start)


def _mutual_information(
    values: torch.Tensor, sampled: torch.Tensor, weights: torch.Tensor, bins: int
) -> torch.Tensor:
    import torch

    centres = torch.linspace(0.0, 1.0, bins, device=values.device)
    width = 1.0 / bins
    section = torch.exp(-0.5 * ((values[:, None] - centres[None]) / width) ** 2)
    section = section / section.sum(1, keepdim=True)
    atlas = torch.exp(-0.5 * ((sampled[..., None] - centres) / width) ** 2)
    atlas = atlas / atlas.sum(-1, keepdim=True)
    joint = torch.einsum("nb,knc->kbc", section * weights[:, None], atlas)
    joint = joint / joint.sum((1, 2), keepdim=True) + 1e-10
    marginal_a = joint.sum(2, keepdim=True)
    marginal_b = joint.sum(1, keepdim=True)
    return (joint * torch.log(joint / (marginal_a * marginal_b))).sum((1, 2))


def _search_block(
    planes: npt.NDArray[np.float64],
    first: npt.NDArray[np.float64],
    volume: torch.Tensor,
    shape: torch.Tensor,
    resolution: torch.Tensor,
    homogeneous: torch.Tensor,
    values: torch.Tensor,
    weights: torch.Tensor,
    native_px_um: float,
    reference_scale: float,
    chosen: SearchSettings,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
]:
    import torch
    import torch.nn.functional as functional

    device = volume.device
    candidates, start_count = len(planes), len(first)
    plane = torch.as_tensor(planes, dtype=torch.float32, device=device)
    plane = plane.repeat_interleave(start_count, 0)
    start = torch.as_tensor(first, dtype=torch.float32, device=device).repeat(candidates, 1, 1)
    eye = torch.eye(2, device=device)
    px_per_mm = 1000.0 / native_px_um

    def sample(linear: torch.Tensor, offset: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
        native = torch.einsum("kij,nj->kni", linear, homogeneous[:, :2]) + offset[:, None, :]
        um = torch.einsum("kij,knj->kni", on[:, :, :2], native) + on[:, None, :, 2]
        normalized = um / resolution / (shape - 1) * 2 - 1
        grid = normalized.flip(-1)[None, :, :, None, :]
        drawn = functional.grid_sample(volume, grid, align_corners=True, padding_mode="zeros")
        return drawn[0, 0, :, :, 0]

    def objective(
        change: torch.Tensor, shift: torch.Tensor, base: torch.Tensor, on: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        linear = base[:, :, :2] @ (eye + change)
        offset = base[:, :, 2] + shift * px_per_mm
        information = _mutual_information(values, sample(linear, offset, on), weights, chosen.bins)
        first_axis = linear[:, :, 0].norm(dim=1).clamp_min(1e-9)
        second_axis = linear[:, :, 1].norm(dim=1).clamp_min(1e-9)
        cosine = (linear[:, :, 0] * linear[:, :, 1]).sum(1) / (first_axis * second_axis)
        shear = cosine**2
        anisotropy = (torch.log(first_axis) - torch.log(second_axis)) ** 2
        size = torch.log(torch.det(linear).abs().clamp_min(1e-12)) / 2
        scale = (size - float(np.log(reference_scale))) ** 2
        penalty = (
            chosen.shear_weight * shear
            + chosen.anisotropy_weight * anisotropy
            + chosen.scale_weight * scale
        )
        return information, penalty

    def refine(
        base: torch.Tensor,
        on: torch.Tensor,
        steps: int,
        rate: float,
        change0: torch.Tensor,
        shift0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        change = change0.clone().requires_grad_(True)
        shift = shift0.clone().requires_grad_(True)
        optimizer = torch.optim.Adam(
            [{"params": [change], "lr": rate}, {"params": [shift], "lr": rate * 3.0}]
        )
        for _ in range(steps):
            optimizer.zero_grad()
            information, penalty = objective(change, shift, base, on)
            (-(information - penalty)).sum().backward()
            optimizer.step()
        return change.detach(), shift.detach()

    zero_change = torch.zeros(len(plane), 2, 2, device=device)
    zero_shift = torch.zeros(len(plane), 2, device=device)
    change, shift = refine(
        start, plane, chosen.first_steps, chosen.learning_rate, zero_change, zero_shift
    )
    with torch.no_grad():
        information, penalty = objective(change, shift, start, plane)
        best = (information - penalty).view(candidates, start_count).argmax(1)
    chosen_rows = torch.arange(candidates, device=device) * start_count + best
    change, shift = refine(
        start[chosen_rows],
        plane[chosen_rows],
        chosen.final_steps,
        chosen.learning_rate * 0.5,
        change[chosen_rows],
        shift[chosen_rows],
    )
    with torch.no_grad():
        base = start[chosen_rows]
        information, penalty = objective(change, shift, base, plane[chosen_rows])
        linear = base[:, :, :2] @ (eye + change)
        offset = base[:, :, 2] + shift * px_per_mm
        maps = torch.cat([linear, offset[:, :, None]], dim=2)
    return (
        (information - penalty).double().cpu().numpy(),
        information.double().cpu().numpy(),
        maps.double().cpu().numpy(),
        best.cpu().numpy().astype(np.int64),
    )
