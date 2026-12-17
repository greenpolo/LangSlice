"""Every section fitted at many candidate planes at once: :func:`fit_at_planes`.

For each section and candidate ``(position, pitch, yaw)`` the section's
in-plane map is fitted there, and the loss it reaches says how well that plane
explains the section; every (section, candidate) pair runs as one batched
gradient descent on the GPU (or the CPU), nothing written. A pair's in-plane
map is the section's current one followed by a move about the tissue's centre
(rotation, scale, stretch, optional shear, shift), starting with the tissue's
centre on the centre of the brain's cut at that plane. Any function of
:func:`default_metric`'s arguments replaces it, such as one built on
:func:`~langslice.engines.stackfit.losses.unexplained`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar

import numpy as np
import torch

from langslice.core.atlas.sampler import AtlasSample, AtlasSampler
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.candidates import tell
from langslice.engines.stackfit import losses
from langslice.engines.stackfit.geometry import PlaneFrame, plane_to_um
from langslice.engines.stackfit.images import StackImages
from langslice.job.activity import reported
from langslice.job.proposal import Proposal
from langslice.job.section import Section
from langslice.runtime.slots import fit_bytes, gpu_turn, release_cached_gpu_memory

Made = TypeVar("Made")


@dataclass(frozen=True)
class PairImages:
    """The images of a batch of (section, candidate) pairs, each ``(m, 1, H, W)``:
    what a loss of :func:`fit_at_planes` reads beside the atlas sample, and
    the search's *settings* (a loss reads its weights there). *masked* says
    whether *tissue* is a mask the caller gave (:class:`StackImages`) or every
    observed pixel. :meth:`once` keeps what a loss derives from them alone for
    the batch's every step."""

    stain: torch.Tensor
    tissue: torch.Tensor
    background: torch.Tensor
    valid: torch.Tensor
    masked: bool = False
    settings: SearchSettings | None = field(default=None, compare=False, repr=False)
    kept: dict[str, Any] = field(default_factory=dict[str, Any], compare=False, repr=False)

    def once(self, name: str, make: Callable[[], Made]) -> Made:
        """``make()``, computed on the batch's first step and kept under *name* for the rest."""
        if name not in self.kept:
            self.kept[name] = make()
        return self.kept[name]


PairMetric = Callable[[AtlasSample, PairImages], torch.Tensor]


@dataclass(frozen=True)
class SearchSettings:
    """The descent of :func:`fit_at_planes`, every part a script may change
    (``fit_at_planes(..., settings=replace(SEARCH, scale=1.15))``).

    *iterations* Adam steps at *rate_shift_px* (fixed image grid pixels) for the shift and
    *rate_shape* for the rotation (radians), log scale, stretch and shear,
    each rate falling on a cosine to *final_rate_share* of itself, with Adam's
    *adam_eps* (a gradient near zero takes a step in proportion); each pair
    answers its best step, not its last. A constant rate with a tiny eps let
    float noise grow into different answers for 9% of pairs by step 120.
    *keep_shape* weighs the squared rotation, stretch and shear, so a section
    does not twist onto a plane it does not belong to. *scale* is the size the
    section is held near, relative to its physical size (tissue that shrank in
    processing is below 1); *keep_scale* weighs the squared log of the fitted
    scale over it. *turns_deg* are the rotations each pair starts from, the
    lowest loss kept. *centre_step_px* is the native-pixel step of the grid the
    brain's centre at a plane is measured on. Each batch takes as many pairs as fit
    in one GPU fit's share of memory, or in what the card has free when it starts
    if that is less (:func:`~langslice.runtime.slots.fit_bytes`), each pair at
    what a measured step of a few pairs took (off a GPU, *bytes_per_pair_pixel*
    per pixel), at most *max_pairs_per_batch*.

    The first *smooth_share* of the steps read every image averaged over pixel
    squares as near *smooth_um* across as whole pixels make them, so a pair
    slides across a millimetre or a few degrees of misfit without catching on
    pixel-scale ripples; the rest read the images as given, and each pair's best
    step is taken from those alone. Images already that coarse, or a
    *smooth_share* of 0 (the default), are read as given throughout. Smoothing
    ran depth searches a quarter to a half faster on four test brains, but over
    the whole axis it tipped one brain's near-tie between two stack sizes, so it
    is off unless asked for.

    *start_from* is where each pair's tissue starts: ``"brain"`` puts the
    tissue's centre on the centre of the brain's cut at the pair's plane;
    ``"held"`` keeps the section's own in-plane placement, moved by how far the
    brain's centre moves between the section's own plane and the pair's. A half
    brain, a patch or a section an agent has already lined up keeps where it lies
    with ``"held"``; ``"brain"`` would put a hemisphere's centre on the midline.
    A section with no position yet starts on the brain's centre either way.
    """

    iterations: int = 120
    rate_shift_px: float = 1.5
    rate_shape: float = 0.02
    final_rate_share: float = 0.05
    adam_eps: float = 1e-4
    keep_shape: float = 3.0
    scale: float = 1.0
    keep_scale: float = 10.0
    turns_deg: tuple[float, ...] = (0.0,)
    centre_step_px: int = 4
    template_weight: float = 0.3
    bytes_per_pair_pixel: int = 170
    max_pairs_per_batch: int = 4096
    smooth_share: float = 0.0
    smooth_um: float = 100.0
    start_from: str = "brain"


SEARCH = SearchSettings()


@dataclass(frozen=True)
class WholeSection:
    """The term :func:`default_metric` reads with no mask: one minus the stain's correlation."""

    weight: float = 1.0
    blurs: tuple[int, ...] = (1, 3, 9)


WHOLE = WholeSection()


def default_metric(sample: AtlasSample, images: PairImages) -> torch.Tensor:
    """``(m,)``: how badly the atlas template explains the section, plus
    ``template_weight`` times one minus the high-passed
    :func:`~losses.correlation` of the stain with the template (the inner
    contrast). With no mask given (``images.masked`` False) the first term is
    one minus the stain's :func:`~losses.correlation` with the template over
    every observed pixel, whose brain-on-ground edge carries the outline; with
    the caller's tissue it is :func:`~losses.outline` on that tissue, and the
    inner contrast is read inside it. Needs a sampler made with
    ``images=("template",)``.
    """
    template = sample["template"][:, None]
    compared = images.tissue * images.valid
    contrast = images.once(
        "template_contrast",
        lambda: losses.CorrelationReference(images.stain, compared, blurs=(1, 3), high_pass=9),
    )
    weight = (SEARCH if images.settings is None else images.settings).template_weight
    inner = weight * (1.0 - contrast.correlation(template))
    if images.masked:
        return losses.outline(sample.inside[:, None], images.tissue, images.background) + inner
    whole = images.once(
        "template_whole",
        lambda: losses.CorrelationReference(images.stain, compared, blurs=WHOLE.blurs),
    )
    return WHOLE.weight * (1.0 - whole.correlation(template)) + inner


@dataclass
class CandidateFits:
    """What :func:`fit_at_planes` found, for ``n`` sections and ``D`` candidates each.

    Attributes
    ----------
    sections
        The sections, in the order given.
    loss
        ``(n, D)``: the loss each pair reached (lower is better).
    positions_mm, pitch_deg, yaw_deg
        ``(n, D)``: the candidate planes.
    affine
        ``(n, D, 2, 3)``: each pair's fitted map from fixed image grid pixels to native
        atlas pixels at its plane.
    digests
        Each section as its images were read (``StackImages.digests``): the
        proposals carry it, so a write refuses a section that changed while
        the search ran (``STALE_INPUT``).
    """

    sections: list[Section]
    loss: np.ndarray
    positions_mm: np.ndarray
    pitch_deg: np.ndarray
    yaw_deg: np.ndarray
    affine: np.ndarray
    digests: dict[str, str] = field(default_factory=dict[str, str])

    def best(self) -> np.ndarray:
        """``(n,)``: each section's candidate with the lowest loss."""
        return np.asarray(self.loss.argmin(axis=1))

    def proposals(self, choice: Any = None, *, note: str = "") -> list[Proposal]:
        """Two proposals per section, its position then its in-plane
        transform, at candidate ``choice[i]`` (default :meth:`best`), the
        transform held at its plane: write them with
        ``job.write(fits.proposals(choice), angles=...)`` where the angles are the
        chosen candidates' (one pitch and yaw for the stack).
        """
        picked = self.best() if choice is None else np.asarray(choice, dtype=np.int64)
        label = note or "candidate-plane fit"
        made: list[Proposal] = []
        for i, (section, k) in enumerate(zip(self.sections, picked, strict=True)):
            position = float(self.positions_mm[i, k])
            angles = (float(self.pitch_deg[i, k]), float(self.yaw_deg[i, k]))
            digest = self.digests.get(section.id)
            made.append(section.placed_at(position, digest=digest))
            made.append(
                section.transform_from(
                    self.affine[i, k],
                    note=label,
                    position_mm=position,
                    angles=angles,
                    digest=digest,
                )
            )
        return made


def _grid(values: Any, n: int, device: Any) -> torch.Tensor:
    held = torch.as_tensor(np.asarray(values, dtype=np.float32), device=device)
    if held.ndim == 0:
        held = held[None, None]
    if held.ndim == 1:
        held = held[None, :]
    return held.expand(n, held.shape[1]) if held.shape[0] == 1 else held


@dataclass(frozen=True)
class _Centres:
    planes: int = 256


CENTRES = _Centres()


def _brain_centres(
    frame: PlaneFrame, sampler: AtlasSampler, to_um: torch.Tensor, step: int
) -> torch.Tensor:
    """``(m, 2)``: the centre of the brain's cut, native pixels, at each plane of *to_um*."""
    rows, cols = frame.shape[frame.row], frame.shape[frame.col]
    height, width = (cols, rows) if frame.transposed else (rows, cols)
    y, x = torch.meshgrid(
        torch.arange(0, height, step, device=to_um.device, dtype=to_um.dtype),
        torch.arange(0, width, step, device=to_um.device, dtype=to_um.dtype),
        indexing="ij",
    )
    xy = torch.stack([x.reshape(-1), y.reshape(-1)], dim=-1)
    found = []
    for start in range(0, int(to_um.shape[0]), CENTRES.planes):
        part = to_um[start : start + CENTRES.planes]
        points = xy @ part[:, :, :2].transpose(1, 2) + part[:, None, :, 2]
        inside = sampler(points).inside
        mass = inside.sum(dim=1, keepdim=True).clamp_min(1e-6)
        found.append((inside @ xy) / mass)
    return torch.cat(found)


@dataclass(frozen=True)
class _Plan:
    """One set of candidates of a batched search: planes, sizes, pairs to fit and start maps."""

    position: torch.Tensor
    pitch: torch.Tensor
    yaw: torch.Tensor
    scale: float
    kept: np.ndarray | None = None
    start: np.ndarray | None = None


def _plan(
    n: int,
    device: Any,
    positions_mm: Any,
    pitch_deg: Any,
    yaw_deg: Any,
    scale: float,
    kept: np.ndarray | None = None,
    start: np.ndarray | None = None,
) -> _Plan:
    position, pitch, yaw = torch.broadcast_tensors(
        _grid(positions_mm, n, device), _grid(pitch_deg, n, device), _grid(yaw_deg, n, device)
    )
    return _Plan(position, pitch, yaw, float(scale), kept, start)


@reported("stackfit.fit_at_planes", "fit")
def fit_at_planes(
    sections: Sequence[Section],
    images: StackImages,
    sampler: AtlasSampler,
    *,
    positions_mm: Any,
    pitch_deg: Any = 0.0,
    yaw_deg: Any = 0.0,
    metric: PairMetric = default_metric,
    shear: bool = False,
    pairs_per_batch: int | None = None,
    settings: SearchSettings = SEARCH,
    initial_transform: Any = None,
) -> CandidateFits:
    """Fit every section of *sections* (read as *images*, in the same order) at
    every candidate plane, on *sampler*'s device.

    Parameters
    ----------
    positions_mm, pitch_deg, yaw_deg
        The candidates: each a number, ``(D,)`` (the same for every section) or
        ``(n, D)`` (each section its own), broadcast together. Many cutting
        angles are tried in one call by giving each candidate its own: tile the
        positions and repeat the angles along ``D``.
    metric
        ``metric(sample, pair_images) -> (m,)`` for a batch of ``m`` pairs; the
        sample is read at the pairs' pixels, shaped ``(m, H, W)``.
    shear
        Also fit a shear (an affine instead of a stretched similarity).
    pairs_per_batch
        Pairs per descent; None fits as many as one GPU fit's share of memory
        holds.
    initial_transform
        ``(n, D, 2, 3)`` maps each pair starts from (the ``affine`` of an
        earlier :class:`CandidateFits` on the same candidates, at coarser
        images, say) in place of the tissue's centre on the brain's, sized to
        the prior as every pair is; a pair whose map is all zero starts on the
        centre.
    """
    plan = _plan(
        len(sections),
        sampler.device,
        positions_mm,
        pitch_deg,
        yaw_deg,
        settings.scale,
        None,
        None if initial_transform is None else np.asarray(initial_transform, dtype=np.float64),
    )
    return _fit(sections, images, sampler, [plan], metric, shear, pairs_per_batch, settings)[0]


def _fit(
    sections: Sequence[Section],
    images: StackImages,
    sampler: AtlasSampler,
    plans: Sequence[_Plan],
    metric: PairMetric,
    shear: bool,
    pairs_per_batch: int | None,
    settings: SearchSettings,
    label: str = "fit_at_planes",
) -> list[CandidateFits]:
    """Every section at every candidate of every plan, as one queue of batches."""
    device = sampler.device
    n = len(sections)
    frame = PlaneFrame.of(sections[0].plane.atlas, sections[0].plane.plane)
    position = torch.cat([plan.position for plan in plans], dim=1)
    pitch = torch.cat([plan.pitch for plan in plans], dim=1)
    yaw = torch.cat([plan.yaw for plan in plans], dim=1)
    widths = [int(plan.position.shape[1]) for plan in plans]
    candidates = sum(widths)
    scale_of = np.repeat([plan.scale for plan in plans], widths)
    own = np.stack([section.fixed_to_moving for section in sections])
    linear = np.repeat(own[:, None], candidates, axis=1)
    warm = np.zeros((n, candidates), bool)
    for plan, low in zip(plans, np.cumsum([0, *widths[:-1]]), strict=True):
        if plan.start is None:
            continue
        given = np.asarray(plan.start, dtype=np.float64)
        usable = np.isfinite(given).all(axis=(-1, -2)) & (given[..., 0, 0] != 0.0)
        high = low + given.shape[1]
        linear[:, low:high][usable] = given[usable]
        warm[:, low:high] = usable
    held = torch.as_tensor(linear, dtype=torch.float32).to(device)
    starts_warm = torch.as_tensor(warm, device=device)
    physical = np.array(
        [section.spacing_um / float(np.sqrt(np.prod(section.plane.px_um))) for section in sections]
    )
    held_size = np.sqrt(np.abs(np.linalg.det(linear[..., :2])))
    size_start = torch.as_tensor(
        np.log(scale_of[None, :] * physical[:, None] / held_size), dtype=torch.float32
    ).to(device)
    stack = PairImages(
        stain=images.stain.to(device),
        tissue=images.tissue.to(device),
        background=images.background.to(device),
        valid=images.valid.to(device),
        masked=images.masked,
    )
    fit_xy = images.fit_xy.to(device)
    held_weight = stack.tissue if images.masked else stack.tissue * stack.stain
    centres = (held_weight[:, 0, ..., None] * fit_xy).sum(dim=(1, 2)) / held_weight.sum(
        dim=(1, 2, 3)
    )[:, None].clamp_min(1e-6)
    out_loss = np.full((n, candidates), np.inf, np.float64)
    out_linear = np.zeros((n, candidates, 2, 3), np.float64)
    turns = np.radians(np.asarray(settings.turns_deg, dtype=np.float64))
    kept = np.concatenate(
        [
            np.ones((n, width), bool) if plan.kept is None else np.asarray(plan.kept, bool)
            for plan, width in zip(plans, widths, strict=True)
        ],
        axis=1,
    )
    rows_kept, cols_kept = np.nonzero(kept)
    rows_all = np.repeat(rows_kept, len(turns))
    cols_all = np.repeat(cols_kept, len(turns))
    turns_all = np.tile(np.arange(len(turns)), len(rows_kept))
    with gpu_turn(device):
        rows_t = torch.as_tensor(rows_kept, device=device)
        cols_t = torch.as_tensor(cols_kept, device=device)
        planes, plane_index = torch.unique(
            torch.stack(
                [position[rows_t, cols_t], pitch[rows_t, cols_t], yaw[rows_t, cols_t]], dim=-1
            ),
            dim=0,
            return_inverse=True,
        )
        with torch.no_grad():
            brain = _brain_centres(
                frame,
                sampler,
                plane_to_um(frame, planes[:, 0], planes[:, 1], planes[:, 2]),
                settings.centre_step_px,
            )
        plane_of = torch.zeros((n, candidates), dtype=torch.long, device=device)
        plane_of[rows_t, cols_t] = plane_index
        moved = _held_offsets(sections, frame, sampler, own, centres, settings)

        default_ref = (
            losses.DefaultReference(
                stack.stain,
                stack.tissue,
                stack.background,
                stack.valid,
                masked=stack.masked,
                whole_weight=WHOLE.weight,
                whole_blurs=WHOLE.blurs,
            )
            if metric is default_metric
            else None
        )
        sep_xy = _separable_xy(fit_xy, centres)
        factor = int(settings.smooth_um // images.um_per_px) if images.um_per_px > 0 else 1
        smooth_steps = int(round(settings.iterations * settings.smooth_share)) if factor > 1 else 0
        smooth_stack: PairImages | None = None
        smooth_fit_xy: torch.Tensor | None = None
        smooth_sep_xy: tuple[torch.Tensor, torch.Tensor] | None = None
        smooth_ref: losses.DefaultReference | None = None
        if smooth_steps:
            smooth_stack, smooth_fit_xy = _smoothed_stack(stack, fit_xy, factor)
            smooth_sep_xy = _separable_xy(smooth_fit_xy, centres)
            if metric is default_metric:
                smooth_ref = losses.DefaultReference(
                    smooth_stack.stain,
                    smooth_stack.tissue,
                    smooth_stack.background,
                    smooth_stack.valid,
                    masked=smooth_stack.masked,
                    whole_weight=WHOLE.weight,
                    whole_blurs=WHOLE.blurs,
                )

        def batch(low: int, high: int) -> _Pairs:
            rows_slice = rows_all[low:high]
            rows = torch.as_tensor(rows_slice, device=device)
            cols = torch.as_tensor(cols_all[low:high], device=device)
            runs = _section_runs(rows_slice)
            pair_images = (
                PairImages(
                    stain=stack.stain[:0],
                    tissue=stack.tissue[:0],
                    background=stack.background[:0],
                    valid=stack.valid[:0],
                    masked=stack.masked,
                    settings=settings,
                )
                if default_ref is not None
                else PairImages(
                    stain=stack.stain[rows],
                    tissue=stack.tissue[rows],
                    background=stack.background[rows],
                    valid=stack.valid[rows],
                    masked=stack.masked,
                    settings=settings,
                )
            )
            pair_sep = _slice_sep_xy(sep_xy, rows, runs)
            pair_smooth_sep = _slice_sep_xy(smooth_sep_xy, rows, runs)
            return _Pairs(
                frame=frame,
                sampler=sampler,
                images=pair_images,
                fit_xy=fit_xy[:0] if pair_sep is not None else fit_xy[rows],
                held=held[rows, cols],
                centre=centres[rows],
                brain=brain[plane_of[rows, cols]] + moved[rows],
                warm=starts_warm[rows, cols],
                plane=(position[rows, cols], pitch[rows, cols], yaw[rows, cols]),
                size_start=size_start[rows, cols],
                turn_start=torch.as_tensor(
                    turns[turns_all[low:high]], dtype=torch.float32, device=device
                ),
                um_per_px=float(images.um_per_px),
                rows=rows,
                runs=runs,
                sep_xy=pair_sep,
                default_ref=default_ref,
                smooth_images=(
                    None
                    if smooth_stack is None or default_ref is not None
                    else PairImages(
                        stain=smooth_stack.stain[rows],
                        tissue=smooth_stack.tissue[rows],
                        background=smooth_stack.background[rows],
                        valid=smooth_stack.valid[rows],
                        masked=smooth_stack.masked,
                        settings=settings,
                    )
                ),
                smooth_fit_xy=(
                    None
                    if smooth_fit_xy is None
                    else (smooth_fit_xy[:0] if pair_smooth_sep is not None else smooth_fit_xy[rows])
                ),
                smooth_sep_xy=pair_smooth_sep,
                smooth_ref=smooth_ref,
            )

        probed = min(PROBE.pairs, len(rows_all))
        per_pair = _probe(batch, probed, device, metric, shear, settings) if probed else None
        pixels = int(images.stain.shape[-1]) * int(images.stain.shape[-2])
        bytes_each = max(1, per_pair or pixels * settings.bytes_per_pair_pixel)

        def batch_size() -> int:
            if pairs_per_batch is not None:
                return max(1, pairs_per_batch)
            fitting = int(fit_bytes(device) // bytes_each)
            return max(1, min(settings.max_pairs_per_batch, fitting))

        size = batch_size()
        teller = _Teller.start(
            label,
            len(rows_all),
            n,
            images.um_per_px,
            -(-len(rows_all) // size),
            settings.iterations,
        )
        start = 0
        while start < len(rows_all):
            if start:
                size = batch_size()
                teller.batches = teller.done + -(-(len(rows_all) - start) // size)
            rows_np = rows_all[start : start + size]
            cols_np = cols_all[start : start + size]
            fitted, reached = _descend(
                batch(start, start + size), metric, shear, settings, teller.step
            )
            start += size
            teller.batch_done()
            order = np.lexsort((reached, cols_np, rows_np))
            first = np.ones(len(order), dtype=bool)
            first[1:] = (np.diff(rows_np[order]) != 0) | (np.diff(cols_np[order]) != 0)
            pick = order[first]
            won = pick[reached[pick] < out_loss[rows_np[pick], cols_np[pick]]]
            out_loss[rows_np[won], cols_np[won]] = reached[won]
            out_linear[rows_np[won], cols_np[won]] = fitted[won]
        teller.end()
        release_cached_gpu_memory()
    positions = position.cpu().numpy().astype(np.float64)
    pitches = pitch.cpu().numpy().astype(np.float64)
    yaws = yaw.cpu().numpy().astype(np.float64)
    found = []
    edges = np.cumsum([0, *widths])
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        found.append(
            CandidateFits(
                sections=list(sections),
                loss=out_loss[:, low:high],
                positions_mm=positions[:, low:high],
                pitch_deg=pitches[:, low:high],
                yaw_deg=yaws[:, low:high],
                affine=out_linear[:, low:high],
                digests=dict(images.digests),
            )
        )
    return found


def _held_offsets(
    sections: Sequence[Section],
    frame: PlaneFrame,
    sampler: AtlasSampler,
    own: np.ndarray,
    centres: torch.Tensor,
    settings: SearchSettings,
) -> torch.Tensor:
    """``(n, 2)`` native pixels added to the brain's centre to start a pair's tissue."""
    device = sampler.device
    n = len(sections)
    if settings.start_from == "brain":
        return torch.zeros((n, 2), device=device)
    if settings.start_from != "held":
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f'start_from is "brain" or "held", not {settings.start_from!r}',
        )
    placed = [i for i, section in enumerate(sections) if section.position_mm is not None]
    offsets = torch.zeros((n, 2), device=device)
    if not placed:
        return offsets
    position = torch.tensor([float(sections[i].position_mm or 0.0) for i in placed], device=device)
    pitch = torch.tensor([float(sections[i].angles[0]) for i in placed], device=device)
    yaw = torch.tensor([float(sections[i].angles[1]) for i in placed], device=device)
    with torch.no_grad():
        brain = _brain_centres(
            frame, sampler, plane_to_um(frame, position, pitch, yaw), settings.centre_step_px
        )
    maps = torch.as_tensor(own[placed], dtype=torch.float32, device=device)
    centre = centres[placed]
    lies = (maps[:, :, :2] @ centre[..., None])[..., 0] + maps[:, :, 2]
    offsets[placed] = lies - brain
    return offsets


@dataclass(frozen=True)
class _Telling:
    """Progress on standard error: a first line, then one at most every *every_s*, then a last."""

    every_s: float = 20.0
    quiet_s: float = 20.0


TELLING = _Telling()


@dataclass
class _Teller:
    label: str
    batches: int
    steps: int
    started: float
    heading: str
    last: float = 0.0
    done: int = 0
    spoke: bool = False

    @classmethod
    def start(
        cls, label: str, pairs: int, sections: int, um: float, batches: int, steps: int
    ) -> _Teller:
        """A teller for *pairs* pairs at *um* per pixel in *batches* batches of *steps* steps."""
        now = time.monotonic()
        heading = (
            f"[stackfit] {label}: {pairs} pairs of {sections} sections at {um:g} um per "
            f"pixel, {batches} batch{'es' if batches != 1 else ''} of {steps} steps"
        )
        teller = cls(label, max(1, batches), max(1, steps), now, heading, last=now)
        if batches > 1:
            teller.say(heading)
        return teller

    def say(self, line: str) -> None:
        tell(line)
        self.spoke = True
        self.last = time.monotonic()

    def step(self, k: int) -> None:
        now = time.monotonic()
        if now - self.last < (TELLING.quiet_s if not self.spoke else TELLING.every_s):
            return
        if not self.spoke:
            self.say(self.heading)
        share = (self.done + k / self.steps) / self.batches
        spent = now - self.started
        left = spent * (1.0 - share) / share if share > 0 else float("nan")
        self.say(
            f"[stackfit] {self.label}: batch {self.done + 1}/{self.batches}, step "
            f"{k}/{self.steps}, {spent:.0f} s so far, about {left:.0f} s left"
        )

    def batch_done(self) -> None:
        self.done += 1

    def end(self) -> None:
        if self.spoke:
            self.say(
                f"[stackfit] {self.label}: done, {self.batches} batch"
                f"{'es' if self.batches != 1 else ''} in {time.monotonic() - self.started:.0f} s"
            )


@dataclass(frozen=True)
class _Probe:
    """One descent step on *pairs* pairs and on the first alone: a loss that is not per pair is
    refused, and the step's peak memory, the pairs' own images among it (*margin* times), sizes
    the batches.
    """

    pairs: int = 16
    margin: float = 1.25
    rtol: float = 1e-3
    atol: float = 1e-5


PROBE = _Probe()


def _probe(
    batch: Callable[[int, int], _Pairs],
    m: int,
    device: torch.device,
    metric: PairMetric,
    shear: bool,
    settings: SearchSettings,
) -> int | None:
    """The bytes each pair beyond the first adds on the GPU (None off it), measured on the first
    *m* pairs of *batch* and on the first alone; refuses a bad metric."""
    one_step = replace(settings, iterations=1)
    together, many = _peak(lambda: batch(0, m), device, metric, shear, one_step)
    if together.shape != (m,):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"the metric gave a value of shape {together.shape} for {m} pairs; it gives one "
            f"value per pair, ({m},){PROBE_HINT}",
        )
    single, one = _peak(lambda: batch(0, 1), device, metric, shear, one_step)
    check_per_pair(float(together[0]), float(single[0]), m)
    if device.type != "cuda":
        return None
    each = (many - one) / (m - 1) if m > 1 else many
    return int(PROBE.margin * max(each, 1))


def _peak(
    make: Callable[[], _Pairs],
    device: torch.device,
    metric: PairMetric,
    shear: bool,
    settings: SearchSettings,
) -> tuple[np.ndarray, int]:
    """The losses after the descent of the batch *make* gives, and the most memory making it and
    its descent added (0 off a GPU)."""
    if device.type != "cuda":
        return _descend(make(), metric, shear, settings)[1], 0
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    reached = _descend(make(), metric, shear, settings)[1]
    torch.cuda.synchronize(device)
    return reached, int(torch.cuda.max_memory_allocated(device) - before)


def check_per_pair(together: float, single: float, pairs: int) -> None:
    """Refuse a loss whose value for a pair (*together* among *pairs*, *single* alone) depends on
    the other pairs of its batch."""
    if not np.isclose(together, single, rtol=PROBE.rtol, atol=PROBE.atol):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"the loss of a pair changes with the other pairs of its batch ({single:.6g} "
            f"alone, {together:.6g} among {pairs}): each pair's value comes from its own "
            f"images and sample only{PROBE_HINT}",
        )


def grid_maps(
    sampler: AtlasSampler, to_um: torch.Tensor, held: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(fit_grid, offset)``: each pair's fixed image grid pixels to the sampler's grid, the 2x2
    part ``(m, 3, 2)`` and the offset ``(m, 3)``, under its held linear map *held* ``(m, 2, 3)`` on
    its plane *to_um*."""
    matrix, shift = held[:, :, :2], held[:, :, 2]
    to_grid = sampler.to_grid
    plane_grid = to_grid[:, :3] @ to_um
    fit_grid = plane_grid[:, :, :2] @ matrix
    offset = (plane_grid[:, :, :2] @ shift[..., None])[..., 0] + plane_grid[:, :, 2]
    return fit_grid, offset + to_grid[:, 3]


class _SeparableAtlasGrid(torch.autograd.Function):
    """Exact :func:`atlas_grid` for separable ``fit_xy`` without storing ``(m, H, W, 2)``."""

    @staticmethod
    def forward(
        ctx: Any,
        moved: torch.Tensor,
        pixel: torch.Tensor,
        rel_x: torch.Tensor,
        rel_y: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(rel_x, rel_y)
        row = torch.addcmul(moved[:, None, None, :], rel_y, pixel[:, None, None, :, 1])
        col = rel_x * pixel[:, None, None, :, 0]
        return row + col

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        rel_x, rel_y = ctx.saved_tensors
        grad_grid = grads[0]
        g_w = grad_grid.sum(dim=1)
        g_h = grad_grid.sum(dim=2)
        grad_moved = g_w.sum(dim=1)
        grad_p0 = (g_w * rel_x[:, 0]).sum(dim=1)
        grad_p1 = (g_h * rel_y[:, :, 0]).sum(dim=1)
        grad_pixel = torch.stack([grad_p0, grad_p1], dim=-1)
        return grad_moved, grad_pixel, None, None


def _separable_xy(
    fit_xy: torch.Tensor, centres: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(rel_x, rel_y)`` ``(n, 1, W, 1)`` and ``(n, H, 1, 1)`` when every section's *fit_xy*
    has constant columns in x and constant rows in y; None otherwise."""
    if fit_xy.ndim != 4 or fit_xy.shape[1] < 1 or fit_xy.shape[2] < 1:
        return None
    x_line = fit_xy[:, :1, :, :1]
    y_line = fit_xy[:, :, :1, 1:]
    if not bool((fit_xy[..., :1] == x_line).all() and (fit_xy[..., 1:] == y_line).all()):
        return None
    rel_x = (x_line - centres[:, None, None, :1]).contiguous()
    rel_y = (y_line - centres[:, None, None, 1:]).contiguous()
    return rel_x, rel_y


def _slice_sep_xy(
    sep_xy: tuple[torch.Tensor, torch.Tensor] | None,
    rows: torch.Tensor,
    runs: tuple[tuple[int, int, int], ...],
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if sep_xy is None:
        return None
    rel_x, rel_y = sep_xy
    if len(runs) == 1:
        sec = runs[0][0]
        return rel_x[sec : sec + 1], rel_y[sec : sec + 1]
    return rel_x[rows], rel_y[rows]


def _section_runs(rows: np.ndarray) -> tuple[tuple[int, int, int], ...]:
    """Contiguous ``(section_index, low, high)`` runs of *rows*."""
    if rows.size == 0:
        return ()
    changes = np.flatnonzero(rows[1:] != rows[:-1]) + 1
    starts = np.concatenate(([0], changes))
    stops = np.concatenate((changes, [len(rows)]))
    return tuple(
        (int(rows[int(low)]), int(low), int(high)) for low, high in zip(starts, stops, strict=True)
    )


def _smoothed_stack(
    stack: PairImages, fit_xy: torch.Tensor, factor: int
) -> tuple[PairImages, torch.Tensor]:
    def pooled(image: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.avg_pool2d(image, factor)

    return (
        PairImages(
            stain=pooled(stack.stain),
            tissue=pooled(stack.tissue),
            background=pooled(stack.background),
            valid=pooled(stack.valid),
            masked=stack.masked,
            settings=stack.settings,
        ),
        pooled(fit_xy.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).contiguous(),
    )


def atlas_grid(
    fit_grid: torch.Tensor,
    offset: torch.Tensor,
    centre: torch.Tensor,
    shift: torch.Tensor,
    move: torch.Tensor,
    fit_xy: torch.Tensor,
) -> torch.Tensor:
    """``(m, H, W, 3)``: the sampler's grid points of fixed image grid pixels *fit_xy*, each pair
    moved in its plane by *move* ``(m, 2, 2)`` about *centre* and by *shift* (:func:`grid_maps`)."""
    relative = fit_xy - centre[:, None, None, :]
    pixel = fit_grid @ move
    moved = (fit_grid @ (centre + shift)[..., None])[..., 0] + offset
    return torch.addcmul(
        torch.addcmul(moved[:, None, None, :], relative[..., :1], pixel[:, None, None, :, 0]),
        relative[..., 1:],
        pixel[:, None, None, :, 1],
    )


def placed_linear(
    held: torch.Tensor, move: torch.Tensor, centre: torch.Tensor, shift: torch.Tensor
) -> torch.Tensor:
    """``(m, 2, 3)``: each pair's fixed image grid to native map, its held map *held* after its
    move."""
    in_fit = torch.cat([move, (centre + shift - (move @ centre[..., None])[..., 0])[..., None]], -1)
    bottom = torch.tensor([0.0, 0.0, 1.0], device=held.device).expand(int(held.shape[0]), 1, 3)
    return held @ torch.cat([in_fit, bottom], dim=1)


PROBE_HINT = (
    ": the pair images are (m, 1, H, W) and the sample's channels (m, H, W), so a "
    "channel takes [:, None] before it meets an image"
)


@dataclass(frozen=True)
class _Pairs:
    """One batch of (section, candidate) pairs and where their descent starts."""

    frame: PlaneFrame
    sampler: AtlasSampler
    images: PairImages
    fit_xy: torch.Tensor
    held: torch.Tensor
    centre: torch.Tensor
    brain: torch.Tensor
    warm: torch.Tensor
    plane: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    size_start: torch.Tensor
    turn_start: torch.Tensor
    um_per_px: float
    rows: torch.Tensor | None = None
    runs: tuple[tuple[int, int, int], ...] = ()
    sep_xy: tuple[torch.Tensor, torch.Tensor] | None = None
    default_ref: losses.DefaultReference | None = None
    smooth_images: PairImages | None = None
    smooth_fit_xy: torch.Tensor | None = None
    smooth_sep_xy: tuple[torch.Tensor, torch.Tensor] | None = None
    smooth_ref: losses.DefaultReference | None = None


def _smoothed(batch: _Pairs, factor: int) -> tuple[PairImages, torch.Tensor]:
    images = batch.images

    def pooled(image: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.avg_pool2d(image, factor)

    fit_xy = pooled(batch.fit_xy.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).contiguous()
    return (
        PairImages(
            stain=pooled(images.stain),
            tissue=pooled(images.tissue),
            background=pooled(images.background),
            valid=pooled(images.valid),
            masked=images.masked,
            settings=images.settings,
        ),
        fit_xy,
    )


def _grid_from(
    fit_grid: torch.Tensor,
    grid_offset: torch.Tensor,
    centre: torch.Tensor,
    shift: torch.Tensor,
    move: torch.Tensor,
    sep_xy: tuple[torch.Tensor, torch.Tensor] | None,
    relative: torch.Tensor | None,
) -> torch.Tensor:
    pixel = fit_grid @ move
    moved = (fit_grid @ (centre + shift)[..., None])[..., 0] + grid_offset
    if sep_xy is not None:
        rel_x, rel_y = sep_xy
        grid = _SeparableAtlasGrid.apply(moved, pixel, rel_x, rel_y)
        assert isinstance(grid, torch.Tensor)
        return grid
    assert relative is not None
    return torch.addcmul(
        torch.addcmul(moved[:, None, None, :], relative[..., :1], pixel[:, None, None, :, 0]),
        relative[..., 1:],
        pixel[:, None, None, :, 1],
    )


def _descend(
    batch: _Pairs,
    metric: PairMetric,
    shear: bool,
    settings: SearchSettings,
    told: Callable[[int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    sampler, held, centre = batch.sampler, batch.held, batch.centre
    device = sampler.device
    m = int(held.shape[0])
    fit_grid, grid_offset = grid_maps(sampler, plane_to_um(batch.frame, *batch.plane), held)
    matrix, offset = held[:, :, :2], held[:, :, 2]
    with torch.no_grad():
        centred = torch.linalg.solve(matrix, (batch.brain - offset)[..., None])[..., 0] - centre
        start = torch.where(batch.warm[:, None], torch.zeros_like(centred), centred)
    turn = batch.turn_start.clone().requires_grad_(True)
    scale = batch.size_start.clone().requires_grad_(True)
    stretch = torch.zeros(m, device=device, requires_grad=True)
    skew = torch.zeros(m, device=device, requires_grad=shear)
    shift = start.clone().requires_grad_(True)
    shape_parts = [turn, scale, stretch] + ([skew] if shear else [])
    on_gpu = device.type == "cuda"
    rates = (settings.rate_shape, settings.rate_shift_px)
    held_rates = [torch.tensor(rate, device=device) if on_gpu else rate for rate in rates]
    optimizer = torch.optim.Adam(
        [
            {"params": shape_parts, "lr": held_rates[0]},
            {"params": [shift], "lr": held_rates[1]},
        ],
        eps=settings.adam_eps,
        fused=on_gpu,
        capturable=on_gpu,
    )
    parts = [turn, scale, stretch, skew, shift]
    best_parts = [part.detach().clone() for part in parts]
    best = torch.full((m,), float("inf"), device=device)

    def make_evaluator(
        images: PairImages,
        fit_xy: torch.Tensor,
        sep_xy: tuple[torch.Tensor, torch.Tensor] | None,
        default_ref: losses.DefaultReference | None,
    ) -> Callable[[], tuple[torch.Tensor, torch.Tensor]]:
        relative = None if sep_xy is not None else (fit_xy - centre[:, None, None, :])
        rows = batch.rows
        runs = batch.runs
        view = (
            default_ref.for_batch(rows, runs)
            if (default_ref is not None and rows is not None)
            else None
        )

        def evaluate() -> tuple[torch.Tensor, torch.Tensor]:
            move = _move(turn, scale, stretch, skew)
            grid = _grid_from(fit_grid, grid_offset, centre, shift, move, sep_xy, relative)
            bent = (turn - batch.turn_start).square() + stretch.square() + skew.square()
            sized = (scale - batch.size_start).square()
            keep = settings.keep_shape * bent + settings.keep_scale * sized
            if default_ref is not None and view is not None:
                if default_ref.fast_unmasked:
                    template = sampler.image_at_grid(grid, "template")[:, None]
                    loss = default_ref.unmasked_loss(template, view, settings.template_weight)
                else:
                    sample = sampler.at_grid(grid)
                    loss = default_ref.masked_loss(
                        sample.inside[:, None],
                        sample["template"][:, None],
                        view,
                        settings.template_weight,
                    )
                return loss + keep, move
            sample = sampler.at_grid(grid)
            return metric(sample, images) + keep, move

        return evaluate

    def keep_best(value: torch.Tensor) -> None:
        better = value < best
        best.copy_(torch.where(better, value, best))
        for part, kept in zip(parts, best_parts, strict=True):
            chosen = better.reshape(-1, *([1] * (part.dim() - 1)))
            kept.copy_(torch.where(chosen, part.detach(), kept))

    def stepper(
        evaluate: Callable[[], tuple[torch.Tensor, torch.Tensor]], tracked: bool
    ) -> Callable[[], None]:
        def step() -> None:
            optimizer.zero_grad(set_to_none=True)
            value = evaluate()[0]
            if tracked:
                with torch.no_grad():
                    keep_best(value.detach())
            value.sum().backward()
            optimizer.step()

        return step

    def at_step(k: int) -> None:
        if told is not None:
            told(k)
        share = _cosine(k, settings.iterations, settings.final_rate_share)
        for group, rate, held_rate in zip(optimizer.param_groups, rates, held_rates, strict=True):
            if isinstance(held_rate, torch.Tensor):
                held_rate.fill_(rate * share)
            else:
                group["lr"] = rate * share

    factor = int(settings.smooth_um // batch.um_per_px) if batch.um_per_px > 0 else 1
    smooth_steps = int(round(settings.iterations * settings.smooth_share)) if factor > 1 else 0
    graphed = metric is default_metric
    if smooth_steps:
        if batch.smooth_ref is not None:
            smooth_eval = make_evaluator(
                batch.images,
                batch.smooth_fit_xy if batch.smooth_fit_xy is not None else batch.fit_xy,
                batch.smooth_sep_xy,
                batch.smooth_ref,
            )
        elif batch.smooth_images is not None and batch.smooth_fit_xy is not None:
            smooth_eval = make_evaluator(
                batch.smooth_images, batch.smooth_fit_xy, batch.smooth_sep_xy, None
            )
        else:
            smooth_images, smooth_xy = _smoothed(batch, factor)
            smooth_eval = make_evaluator(smooth_images, smooth_xy, None, None)
        _run_steps(stepper(smooth_eval, False), smooth_steps, device, graphed, at_step)
    main_eval = make_evaluator(batch.images, batch.fit_xy, batch.sep_xy, batch.default_ref)
    _run_steps(
        stepper(main_eval, True),
        settings.iterations - smooth_steps,
        device,
        graphed,
        lambda k: at_step(smooth_steps + k),
    )
    with torch.no_grad():
        keep_best(main_eval()[0])
        for part, kept in zip(parts, best_parts, strict=True):
            part.copy_(kept)
        value, move = main_eval()
    with torch.no_grad():
        fitted = placed_linear(held, move, centre, shift)
    return fitted.cpu().numpy().astype(np.float64), value.detach().cpu().numpy()


@dataclass(frozen=True)
class _Graphing:
    """Default-loss descents on a GPU run *warmup_steps* eagerly, then one CUDA graph per step;
    a script's own loss never graphs.
    """

    warmup_steps: int = 3


GRAPHING = _Graphing()


def _run_steps(
    step: Callable[[], None],
    count: int,
    device: torch.device,
    graphed: bool,
    before: Callable[[int], None],
) -> None:
    """Run *step* *count* times, ``before(k)`` ahead of step ``k``, graphed when asked.

    A graphed run first hands the last batch's graph memory back, so its warm-up does not stack
    on it, and warms up on its thread's one side stream: cuBLAS keeps a workspace for every
    stream it has run on, so a new stream per batch held 64 MB more each time, up to 2 GB.
    """
    if device.type != "cuda" or not graphed:
        for k in range(count):
            before(k)
            step()
        return
    torch.cuda.empty_cache()
    main = torch.cuda.current_stream(device)
    side = _side_stream(device)
    side.wait_stream(main)
    warmup = min(count, GRAPHING.warmup_steps)
    with torch.cuda.stream(side):
        for k in range(warmup):
            before(k)
            step()
    main.wait_stream(side)
    if count <= warmup:
        return
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        step()
    for k in range(warmup, count):
        before(k)
        graph.replay()


class _SideStreams(threading.local):
    """Each thread's side stream per device."""

    def __init__(self) -> None:
        self.made: dict[torch.device, torch.cuda.Stream] = {}


_SIDE_STREAMS = _SideStreams()


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    """This thread's side stream on *device*, made once."""
    made = _SIDE_STREAMS.made
    if device not in made:
        made[device] = torch.cuda.Stream(device)
    return made[device]


def _cosine(k: int, count: int, floor: float) -> float:
    """The share of its rate step *k* of *count* takes: 1 at the first, *floor* at the last."""
    if count <= 1:
        return 1.0
    return floor + (1.0 - floor) * 0.5 * (1.0 + float(np.cos(np.pi * k / (count - 1))))


def _move(
    turn: torch.Tensor, scale: torch.Tensor, stretch: torch.Tensor, skew: torch.Tensor
) -> torch.Tensor:
    cos, sin = torch.cos(turn), torch.sin(turn)
    rotation = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
    across, down = torch.exp(scale + stretch), torch.exp(scale - stretch)
    zero = torch.zeros_like(scale)
    shape = torch.stack([torch.stack([across, skew * down], -1), torch.stack([zero, down], -1)], -2)
    return rotation @ shape


def ordered_choice(
    cost: Any,
    positions_mm: Any,
    *,
    spacing_mm: Any = None,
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
    are the caller's to know.
    """
    table, links = _ordered_links(cost, positions_mm, spacing_mm, spacing_weight, descending)
    n, count = table.shape
    total = table[0].copy()
    back = np.zeros((n, count), dtype=np.int64)
    for i in range(1, n):
        joined = total[:, None] + links(i)
        back[i] = np.argmin(joined, axis=0)
        total = joined[back[i], np.arange(count)] + table[i]
    if not np.isfinite(total).any():
        raise ValueError("no candidates put the sections in order")
    chosen = np.zeros(n, dtype=np.int64)
    chosen[-1] = int(np.argmin(total))
    for i in range(n - 1, 0, -1):
        chosen[i - 1] = back[i, chosen[i]]
    return chosen


def ordered_cost(
    cost: Any,
    positions_mm: Any,
    choice: Any,
    *,
    spacing_mm: Any = None,
    spacing_weight: float = 1.0,
    descending: bool = False,
) -> float:
    """What :func:`ordered_choice` (same arguments) weighs a path by: each
    section's ``cost[i, choice[i]]`` plus the spacing prior's cost of each
    step (infinite out of order).
    """
    table, links = _ordered_links(cost, positions_mm, spacing_mm, spacing_weight, descending)
    picked = np.asarray(choice, dtype=np.int64)
    total = float(table[np.arange(len(picked)), picked].sum())
    for i in range(1, len(picked)):
        total += float(links(i)[picked[i - 1], picked[i]])
    return total


def _ordered_links(
    cost: Any, positions_mm: Any, spacing_mm: Any, spacing_weight: float, descending: bool
) -> tuple[np.ndarray, Callable[[int], np.ndarray]]:
    """The cost table of :func:`ordered_choice` and each ``(D, D)`` step cost into section ``i``."""
    table = np.asarray(cost, dtype=np.float64)
    n, count = table.shape
    places = np.broadcast_to(np.asarray(positions_mm, dtype=np.float64), (n, count))
    sign = -1.0 if descending else 1.0
    steps = (
        None
        if spacing_mm is None
        else np.broadcast_to(np.asarray(spacing_mm, dtype=np.float64), (max(n - 1, 0),))
    )

    def links(i: int) -> np.ndarray:
        step = sign * (places[i][None, :] - places[i - 1][:, None])
        joined = np.where(step > 0, 0.0, np.inf)
        if steps is not None:
            wanted = steps[i - 1]
            joined = joined + spacing_weight * np.square((step - wanted) / wanted)
        return joined

    return table, links


def ordered_slack(
    cost: Any,
    positions_mm: Any,
    *,
    spacing_mm: Any = None,
    spacing_weight: float = 1.0,
    descending: bool = False,
) -> np.ndarray:
    """``(n, D)``: how much more than the best ordered path
    (:func:`ordered_choice`, same arguments) the best ordered path through
    candidate ``k`` of section ``i`` costs: 0 on the best path, infinite
    where no ordered path passes.
    """
    table, links = _ordered_links(cost, positions_mm, spacing_mm, spacing_weight, descending)
    n, count = table.shape
    forward = np.empty((n, count))
    forward[0] = table[0]
    for i in range(1, n):
        forward[i] = (forward[i - 1][:, None] + links(i)).min(axis=0) + table[i]
    backward = np.zeros((n, count))
    for i in range(n - 2, -1, -1):
        backward[i] = (links(i + 1) + (table[i + 1] + backward[i + 1])[None, :]).min(axis=1)
    best = float(forward[-1].min())
    if not np.isfinite(best):
        raise ValueError("no candidates put the sections in order")
    return forward + backward - best


@dataclass
class OrderedPool:
    """What :func:`ordered_pool` finds over every ordered path at once.

    Attributes
    ----------
    free_energy
        ``-tau * log(sum over ordered paths of exp(-cost / tau))``: the least
        path cost when one path stands alone, lower when many paths near it
        cost nearly as little (a broad valley of depths). At ``tau`` 0 it is
        the least cost itself.
    marginals
        ``(n, D)``: each candidate's share of the paths' weight, each row
        summing to 1 (one-hot on the least path at ``tau`` 0).
    expected_mm, spread_mm
        ``(n,)``: each section's position averaged over the marginals, and
        how far they spread around it (the depth's uncertainty; 0 at ``tau`` 0).
    """

    free_energy: float
    marginals: np.ndarray
    expected_mm: np.ndarray
    spread_mm: np.ndarray


def ordered_pool(
    cost: Any,
    positions_mm: Any,
    *,
    tau: float,
    spacing_mm: Any = None,
    spacing_weight: float = 1.0,
    descending: bool = False,
) -> OrderedPool:
    """Every ordered path of :func:`ordered_choice` (same arguments) weighed
    by ``exp(-cost / tau)``, summed exactly by dynamic programming in log
    space (:class:`OrderedPool`). *tau* is in the cost's units: a path that
    costs *tau* more than another weighs ``1/e`` of it.
    """
    table, links = _ordered_links(cost, positions_mm, spacing_mm, spacing_weight, descending)
    n, count = table.shape
    places = np.broadcast_to(np.asarray(positions_mm, dtype=np.float64), (n, count))
    if tau <= 0:
        choice = ordered_choice(
            cost,
            positions_mm,
            spacing_mm=spacing_mm,
            spacing_weight=spacing_weight,
            descending=descending,
        )
        marginals = np.zeros((n, count))
        marginals[np.arange(n), choice] = 1.0
        total = ordered_cost(
            cost,
            positions_mm,
            choice,
            spacing_mm=spacing_mm,
            spacing_weight=spacing_weight,
            descending=descending,
        )
        expected = places[np.arange(n), choice]
        return OrderedPool(total, marginals, expected, np.zeros(n))
    forward = np.empty((n, count))
    forward[0] = table[0]
    for i in range(1, n):
        forward[i] = _soft_min(forward[i - 1][:, None] + links(i), tau, axis=0) + table[i]
    backward = np.zeros((n, count))
    for i in range(n - 2, -1, -1):
        backward[i] = _soft_min(
            links(i + 1) + (table[i + 1] + backward[i + 1])[None, :], tau, axis=1
        )
    free = float(_soft_min(forward[-1], tau, axis=0))
    if not np.isfinite(free):
        raise ValueError("no candidates put the sections in order")
    weight = np.exp(-(forward + backward - free) / tau)
    weight = np.where(np.isfinite(weight), weight, 0.0)
    marginals = weight / weight.sum(axis=1, keepdims=True).clip(min=1e-300)
    expected = (marginals * np.where(np.isfinite(places), places, 0.0)).sum(axis=1)
    spread = np.sqrt((marginals * np.square(places - expected[:, None])).sum(axis=1))
    return OrderedPool(free, marginals, expected, spread)


def _soft_min(values: np.ndarray, tau: float, axis: int) -> np.ndarray:
    low = np.min(values, axis=axis, keepdims=True)
    safe = np.where(np.isfinite(low), low, 0.0)
    summed = np.exp(-(values - safe) / tau).sum(axis=axis, keepdims=True)
    with np.errstate(divide="ignore"):
        out = safe - tau * np.log(summed)
    out = np.where(np.isfinite(low), out, np.inf)
    return np.squeeze(out, axis=axis)


@dataclass(frozen=True)
class DepthSearchSettings:
    """How :func:`search_depths` finds the stack's size and depths.

    Every section is fitted at every candidate at the sizes *scales*, held
    hard (*keep_scale*), with the images read at *coarse_um* per pixel; when
    the best size is the first or last, the sizes go on one grid step further
    that way, up to *extend* times within *scale_limits*; then *refine_step*
    either side of the best. One candidate per section is kept in cutting order
    (:func:`ordered_choice`, *spacing_weight* on the spacing prior). Then, at
    the caller's own pixel size, the best size and the one *refine_step* either
    side are fitted again, each only at the candidates its coarse ordered path
    could still take: those within *window_mm* of the path and those whose
    :func:`ordered_slack` is under *slack* per section (at least *slack_floor*),
    at most *most_kept* per section. The size whose ordered choice costs least
    at the caller's pixel size is the stack's (sections of one brain shrank or
    swelled together, so a single size tells planes apart that a free size per
    section does not). With *coarse_um* None, or images already that coarse, the
    first pass is the only one.

    Every other coarse size whose total comes within *size_slack* per section
    (at least *size_slack_floor*) of the best goes on to the fine pass too, at
    most *most_close_sizes* of them, least total first. With *pool_tau* above 0,
    sizes (and :func:`search_angles`'s angles) compare by the free energy of all
    their ordered paths (:func:`ordered_pool`) instead of the cost of the least
    one; the chosen path stays the least one. A size or angle whose total comes
    within *tie_per_section* per section of the kept one and whose sections'
    paired differences from it stand less than *tie_z* standard errors from 0,
    either way, is reported as a tie (:class:`Tie`): one to settle by looking at
    both.

    :func:`search_angles` runs that search at one angle, then fits every other
    angle at its size, at the candidates within *angle_window_mm* of its path: a
    few degrees of tilt moves a section's best depth by much less than that.
    """

    scales: tuple[float, ...] = (0.9, 1.0, 1.1, 1.2, 1.3)
    refine_step: float = 0.05
    keep_scale: float = 10.0
    spacing_weight: float = 0.3
    coarse_um: float | None = 100.0
    extend: int = 2
    scale_limits: tuple[float, float] = (0.5, 2.0)
    window_mm: float = 0.4
    slack: float = 0.02
    slack_floor: float = 0.15
    most_kept: int = 25
    angle_window_mm: float = 0.6
    size_slack: float = 0.01
    size_slack_floor: float = 0.1
    most_close_sizes: int = 2
    pool_tau: float = 0.0
    tie_per_section: float = 0.005
    tie_z: float = 2.0


DEPTH_SEARCH = DepthSearchSettings()


@dataclass(frozen=True)
class _CoarseRead:
    share: float = 0.85


COARSE_READ = _CoarseRead()


@dataclass(frozen=True)
class Tie:
    """A size of a :class:`DepthSearch`, or an angle pair of an
    :class:`AngleSearch`, measured against the kept one.

    *label* is the size, or the ``(pitch, yaw)`` pair; *extra* how much more
    its total is (*extra_per_section* per section); *paired_z* the mean of
    its sections' loss differences from the kept one's over their standard
    error (within 2 of 0 the sections do not tell the two apart; below -2
    its sections fit better and the spacing prior or the pooling decided);
    *better_share* the share of sections it fits better; *depth_shift_mm* the
    median distance between the two paths' positions.
    """

    label: Any
    extra: float
    extra_per_section: float
    paired_z: float
    better_share: float
    depth_shift_mm: float


@dataclass
class DepthSearch:
    """What :func:`search_depths` found.

    Attributes
    ----------
    scales, totals
        Each size fitted at the caller's pixel size and the cost of its
        ordered choice (lower is better).
    fits
        Each size's :class:`CandidateFits`, in the order of *scales*; a
        candidate the coarse pass ruled out keeps an infinite loss.
    scale
        The size kept: the stack's tissue size over its physical size.
    choice
        ``(n,)``: each section's candidate at that size, in cutting order.
    coarse_scales, coarse_totals
        The sizes of the coarse pass and their ordered costs (empty when
        there was one pass).
    choices
        Each size's ordered choice, in the order of *scales*.
    ties
        The sizes that come close to the kept one (:class:`Tie`), least
        extra first.
    """

    scales: list[float]
    totals: list[float]
    fits: list[CandidateFits]
    scale: float
    choice: np.ndarray
    coarse_scales: list[float] = field(default_factory=list[float])
    coarse_totals: list[float] = field(default_factory=list[float])
    choices: list[np.ndarray] = field(default_factory=list[np.ndarray])
    ties: list[Tie] = field(default_factory=list[Tie])

    @property
    def kept(self) -> CandidateFits:
        return self.fits[self.scales.index(self.scale)]

    @property
    def positions_mm(self) -> np.ndarray:
        fits = self.kept
        return fits.positions_mm[np.arange(len(self.choice)), self.choice]

    def proposals(self, *, note: str = "") -> list[Proposal]:
        return self.kept.proposals(self.choice, note=note or "depth search")


@reported("stackfit.search_depths", "search")
def search_depths(
    sections: Sequence[Section],
    images: StackImages,
    sampler: AtlasSampler,
    *,
    positions_mm: Any,
    pitch_deg: Any = 0.0,
    yaw_deg: Any = 0.0,
    spacing_mm: Any = None,
    descending: bool = False,
    metric: PairMetric = default_metric,
    settings: SearchSettings = SEARCH,
    search: DepthSearchSettings = DEPTH_SEARCH,
) -> DepthSearch:
    """For sections imaged like the atlas image, not stained histology:
    where each section of a stack lies along the slicing axis, every
    section fitted at every candidate position (:func:`fit_at_planes`) at a
    few stack sizes on coarse images, one candidate per section kept in
    cutting order (:func:`ordered_choice`, with *spacing_mm* the expected
    step, one number or one per step), then the best sizes fitted again at
    *images*' own pixel size near the coarse ordered path, and the size whose
    choice costs least kept (:class:`DepthSearchSettings`). *sections* are in
    cutting order (rising positions, falling with *descending*). The angles
    are the caller's; to compare several pitch and yaw pairs,
    :func:`search_angles` runs them all in one batched search. The loss
    scores how much each section looks like the atlas image, so it finds
    depths only where the sections are imaged like it. December 2026, at the
    true cutting angles, candidates over the whole axis: on four Allen
    two-photon brains against the Allen two-photon template it put the median
    section 19 to 51 um from Allen's placement, and 86 to 97% of sections
    scored best within 0.3 mm of their own depth; on ten stained series (DAB,
    DAPI) against their curators it put the median section 68 to 320 um off,
    shifted six of the stacks by 80 to 270 um, and only 9 to 79% of sections
    scored best within 0.3 mm, so the cutting order and the spacing carried
    the answer. *positions_mm* may be each section's own, ``(n, D)``:
    candidates around a placement read from the anatomy take a minute or two,
    over the whole axis ten minutes or more on a shared GPU.
    """
    return _depth_search_at(
        sections,
        images,
        sampler,
        positions_mm=positions_mm,
        pitch_deg=pitch_deg,
        yaw_deg=yaw_deg,
        spacing_mm=spacing_mm,
        descending=descending,
        metric=metric,
        settings=settings,
        search=search,
    )


@dataclass
class AngleSearch:
    """What :func:`search_angles` found.

    Attributes
    ----------
    angles
        The ``(pitch, yaw)`` pairs tried, in the order given.
    searches
        Each pair's :class:`DepthSearch`.
    totals
        Each pair's least total (its kept size's): lower is better.
    best
        The index of the pair with the least total.
    reference
        The index of the pair the depths were searched at (the one nearest
        the middle of *angles*); every pair was then fitted near its path.
    ties
        The pairs that come close to the best one (:class:`Tie`), least
        extra first.
    """

    angles: list[tuple[Any, Any]]
    searches: list[DepthSearch]
    totals: list[float]
    best: int
    reference: int = 0
    ties: list[Tie] = field(default_factory=list[Tie])

    @property
    def kept(self) -> DepthSearch:
        return self.searches[self.best]


_Tried = dict[float, tuple[float, CandidateFits, np.ndarray]]


@reported("stackfit.search_angles", "search")
def search_angles(
    sections: Sequence[Section],
    images: StackImages,
    sampler: AtlasSampler,
    *,
    positions_mm: Any,
    angles: Sequence[tuple[Any, Any]],
    spacing_mm: Any = None,
    descending: bool = False,
    metric: PairMetric = default_metric,
    settings: SearchSettings = SEARCH,
    search: DepthSearchSettings = DEPTH_SEARCH,
) -> AngleSearch:
    """For sections imaged like the atlas image, not stained histology:
    the stack's depths at many ``(pitch, yaw)`` pairs (each a number, or
    per candidate as :func:`fit_at_planes` takes them), the pairs compared
    by the cost of their ordered choice (:func:`ordered_cost`). December
    2026, every section at its true depth: a 3-degree tilt raised the loss a
    median 0.029 per section on four Allen two-photon brains and 0.0038 on ten
    stained series, three of which scored a tilt below the true angles.
    :func:`search_depths` runs once, at the pair nearest the middle of
    *angles* (:attr:`AngleSearch.reference`); then every pair, that one too,
    is fitted in one batched pass at the images' own pixel size, only at the
    candidates within ``search.angle_window_mm`` of that path, each starting
    from the map found there, at the size found there and one ``refine_step``
    either side, and a pair's size goes on outward while its best is the last
    one tried: every pair is fitted the same way, so their totals compare. A
    sweep of angles so costs about one depth search, not one per angle; to
    search each pair's depths over every candidate, call :func:`search_depths`
    at it.
    """
    if not angles:
        raise ValueError("search_angles needs at least one (pitch, yaw) pair")
    middle = _middle(angles)
    first = _depth_search_at(
        sections,
        images,
        sampler,
        positions_mm=positions_mm,
        pitch_deg=angles[middle][0],
        yaw_deg=angles[middle][1],
        spacing_mm=spacing_mm,
        descending=descending,
        metric=metric,
        settings=settings,
        search=search,
    )
    if len(angles) == 1:
        return AngleSearch(list(angles), [first], [min(first.totals)], 0, 0)
    every = list(range(len(angles)))
    n = len(sections)
    held = replace(settings, keep_scale=search.keep_scale)
    order = {
        "spacing_mm": spacing_mm,
        "spacing_weight": search.spacing_weight,
        "descending": descending,
    }
    grid = first.kept.positions_mm
    near = np.abs(grid - first.positions_mm[:, None]) <= search.angle_window_mm + 1e-9
    warm = first.kept.affine
    tables: dict[int, _Tried] = {a: {} for a in every}

    def run(wanted: list[tuple[int, float]]) -> None:
        low, high = search.scale_limits
        kept = [(a, s) for a, s in wanted if low <= s <= high and s not in tables[a]]
        if not kept:
            return
        plans = [
            _plan(n, sampler.device, grid, angles[a][0], angles[a][1], scale, near, warm)
            for a, scale in kept
        ]
        found = _fit(sections, images, sampler, plans, metric, False, None, held, "angle sweep")
        for (a, scale), fits in zip(kept, found, strict=True):
            total, choice = _judge(fits, order, search)
            tables[a][scale] = (total, fits, choice)

    size = round(float(first.scale), 4)
    steps = (size, *(round(s, 4) for s in _around(size, search.refine_step)))
    run([(a, s) for a in every for s in steps])
    for _ in range(search.extend):
        run([(a, round(s, 4)) for a in every for s in _outward(tables[a], (), search.refine_step)])
    searches = [_depth_search(tables[a], {}, search) for a in every]
    totals = [min(found.totals) for found in searches]
    best = int(np.argmin(totals))
    return AngleSearch(
        list(angles), searches, totals, best, middle, _angle_ties(angles, searches, best, search)
    )


def _middle(angles: Sequence[tuple[Any, Any]]) -> int:
    held = np.array([[float(np.mean(pitch)), float(np.mean(yaw))] for pitch, yaw in angles])
    return int(np.argmin(np.square(held - held.mean(axis=0)).sum(axis=1)))


def _depth_search_at(
    sections: Sequence[Section],
    images: StackImages,
    sampler: AtlasSampler,
    *,
    positions_mm: Any,
    pitch_deg: Any,
    yaw_deg: Any,
    spacing_mm: Any,
    descending: bool,
    metric: PairMetric,
    settings: SearchSettings,
    search: DepthSearchSettings,
) -> DepthSearch:
    """``search_depths`` at one pair of angles: the sizes fitted coarse, then the best again at
    *images*' own pixel size near the coarse path when that is finer."""
    n = len(sections)
    device = sampler.device
    held = replace(settings, keep_scale=search.keep_scale)
    order = {
        "spacing_mm": spacing_mm,
        "spacing_weight": search.spacing_weight,
        "descending": descending,
    }
    coarse_um = search.coarse_um
    two_pass = coarse_um is not None and images.um_per_px < COARSE_READ.share * coarse_um
    first = images.at(sections, coarse_um) if coarse_um is not None and two_pass else images
    coarse: _Tried = {}

    def run(table: _Tried, read: StackImages, wanted: list[tuple[float, Any, Any]]) -> None:
        if not wanted:
            return
        plans = [
            _plan(n, device, positions_mm, pitch_deg, yaw_deg, scale, kept, start)
            for scale, kept, start in wanted
        ]
        found = _fit(
            sections,
            read,
            sampler,
            plans,
            metric,
            False,
            None,
            held,
            f"depth search, {len(plans)} size{'s' if len(plans) != 1 else ''}",
        )
        for (scale, _, _), fits in zip(wanted, found, strict=True):
            total, choice = _judge(fits, order, search)
            table[scale] = (total, fits, choice)

    def fresh(table: _Tried, scales: Sequence[float]) -> list[float]:
        low, high = search.scale_limits
        keys: list[float] = []
        for scale in scales:
            key = round(float(scale), 4)
            if low <= key <= high and key not in table and key not in keys:
                keys.append(key)
        return keys

    def coarse_sizes(scales: Sequence[float]) -> None:
        run(coarse, first, [(key, None, None) for key in fresh(coarse, scales)])

    grid = sorted(round(float(value), 4) for value in search.scales)
    coarse_sizes(grid)
    for _ in range(search.extend):
        coarse_sizes(_outward(coarse, grid, search.refine_step))
    coarse_sizes(_around(_least(coarse), search.refine_step))
    if not two_pass:
        return _depth_search(coarse, {}, search)
    fine: _Tried = {}

    def fine_sizes(scales: Sequence[float]) -> None:
        keys = fresh(fine, scales)
        run(coarse, first, [(key, None, None) for key in keys if key not in coarse])
        run(
            fine,
            images,
            [(key, _near_path(coarse[key], order, search), coarse[key][1].affine) for key in keys],
        )

    fine_sizes(_contenders(coarse, n, search))
    for _ in range(search.extend):
        fine_sizes(_outward(fine, (), search.refine_step))
    return _depth_search(fine, coarse, search)


def _judge(
    fits: CandidateFits, order: dict[str, Any], search: DepthSearchSettings
) -> tuple[float, np.ndarray]:
    """A size's (or angle's) total and ordered choice: least path cost, or its free energy."""
    choice = ordered_choice(fits.loss, fits.positions_mm, **order)
    if search.pool_tau > 0:
        pooled = ordered_pool(fits.loss, fits.positions_mm, tau=search.pool_tau, **order)
        return pooled.free_energy, choice
    return ordered_cost(fits.loss, fits.positions_mm, choice, **order), choice


def _contenders(table: _Tried, n: int, search: DepthSearchSettings) -> list[float]:
    """The sizes the fine pass refits from a coarse *table*: the best, its neighbours, close."""
    best = _least(table)
    margin = max(search.size_slack_floor, search.size_slack * n)
    wanted = [best, *_around(best, search.refine_step)]
    for key in sorted(table, key=lambda key: table[key][0]):
        if table[key][0] - table[best][0] <= margin and key not in wanted:
            wanted.append(key)
    close = wanted[3:][: max(0, search.most_close_sizes)]
    return wanted[:3] + close


def _tie(
    label: Any,
    kept: tuple[float, CandidateFits, np.ndarray],
    other: tuple[float, CandidateFits, np.ndarray],
) -> Tie:
    rows = np.arange(len(kept[2]))
    mine = kept[1].loss[rows, kept[2]]
    theirs = other[1].loss[rows, other[2]]
    differences = theirs - mine
    n = len(differences)
    spread = float(np.std(differences, ddof=1)) if n > 1 else 0.0
    mean = float(np.mean(differences))
    z = mean / (spread / np.sqrt(n)) if spread > 0 else (np.copysign(np.inf, mean) if mean else 0.0)
    shift = np.abs(other[1].positions_mm[rows, other[2]] - kept[1].positions_mm[rows, kept[2]])
    extra = float(other[0] - kept[0])
    return Tie(
        label,
        extra,
        extra / max(1, n),
        float(z),
        float(np.mean(differences < 0)),
        float(np.median(shift)),
    )


def _is_tie(tie: Tie, search: DepthSearchSettings) -> bool:
    return tie.extra_per_section < search.tie_per_section and abs(tie.paired_z) < search.tie_z


def _depth_search(table: _Tried, coarse: _Tried, search: DepthSearchSettings) -> DepthSearch:
    """One angle's :class:`DepthSearch` from its final *table* (and *coarse* one), ties measured."""
    sizes = sorted(table)
    kept = _least(table)
    ties = [_tie(key, table[kept], table[key]) for key in sizes if key != kept]
    ties = sorted((tie for tie in ties if _is_tie(tie, search)), key=lambda tie: tie.extra)
    return DepthSearch(
        scales=sizes,
        totals=[table[key][0] for key in sizes],
        fits=[table[key][1] for key in sizes],
        scale=kept,
        choice=table[kept][2],
        coarse_scales=sorted(coarse),
        coarse_totals=[coarse[key][0] for key in sorted(coarse)],
        choices=[table[key][2] for key in sizes],
        ties=ties,
    )


def _angle_ties(
    angles: Sequence[tuple[Any, Any]],
    searches: list[DepthSearch],
    best: int,
    search: DepthSearchSettings,
) -> list[Tie]:

    def entry(found: DepthSearch) -> tuple[float, CandidateFits, np.ndarray]:
        return min(found.totals), found.kept, found.choice

    kept = entry(searches[best])
    ties = [_tie(angles[a], kept, entry(found)) for a, found in enumerate(searches) if a != best]
    return sorted((tie for tie in ties if _is_tie(tie, search)), key=lambda tie: tie.extra)


def _least(table: _Tried) -> float:
    return min(table, key=lambda key: table[key][0])


def _around(scale: float, step: float) -> tuple[float, float]:
    return (scale - step, scale + step)


def _outward(table: _Tried, grid: Sequence[float], step: float) -> list[float]:
    """The next size past the first or last of *table*'s sizes when the best is there."""
    tried = sorted(table)
    best = _least(table)
    if len(tried) < 2 or best not in (tried[0], tried[-1]):
        return []
    spacing = float(np.diff(grid).min()) if len(grid) > 1 else step
    return [best - spacing] if best == tried[0] else [best + spacing]


def _near_path(
    tried: tuple[float, CandidateFits, np.ndarray],
    order: dict[str, Any],
    search: DepthSearchSettings,
) -> np.ndarray:
    """``(n, D)``: the candidates a coarse fit leaves for the fine one."""
    _, fits, choice = tried
    n = len(choice)
    slack = ordered_slack(fits.loss, fits.positions_mm, **order)
    path = fits.positions_mm[np.arange(n), choice]
    near = np.abs(fits.positions_mm - path[:, None]) <= search.window_mm + 1e-9
    margin = max(search.slack_floor, search.slack * n)
    wanted = near | (slack <= margin)
    rank = np.where(near, -1.0, np.where(wanted, slack, np.inf))
    order_of = np.argsort(rank, axis=1, kind="stable")[:, : search.most_kept]
    kept = np.zeros_like(wanted)
    np.put_along_axis(kept, order_of, True, axis=1)
    return kept & wanted
