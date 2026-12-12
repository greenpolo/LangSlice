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
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar

import numpy as np
import torch

from langslice.engines.stackfit import losses
from langslice.engines.stackfit.geometry import PlaneFrame, plane_to_um
from langslice.engines.stackfit.images import StackImages
from langslice.library.proposal import Proposal
from langslice.library.sampler import AtlasSample, AtlasSampler
from langslice.library.section import Section
from langslice.runtime.gpu import GIB_PER_GPU_FIT, gpu_turn

Made = TypeVar("Made")


@dataclass(frozen=True)
class PairImages:
    """The images of a batch of (section, candidate) pairs, each ``(m, 1, H, W)``:
    what a loss of :func:`fit_at_planes` reads beside the atlas sample.
    :meth:`once` keeps what a loss derives from them alone for the batch's
    every step."""

    stain: torch.Tensor
    tissue: torch.Tensor
    background: torch.Tensor
    valid: torch.Tensor
    kept: dict[str, Any] = field(default_factory=dict[str, Any], compare=False, repr=False)

    def once(self, name: str, make: Callable[[], Made]) -> Made:
        """``make()``, computed on the batch's first step and kept under *name*
        for the rest: the section's side of a loss, which the descent never
        changes."""
        if name not in self.kept:
            self.kept[name] = make()
        return self.kept[name]


Loss = Callable[[AtlasSample, PairImages], torch.Tensor]


@dataclass(frozen=True)
class SearchSettings:
    """The descent of :func:`fit_at_planes`, every part a script may change
    (``fit_at_planes(..., settings=replace(SEARCH, scale=1.15))``).

    *iterations* Adam steps at *rate_shift_px* (fit pixels) for the shift and
    *rate_shape* for the rotation (radians), log scale, stretch and shear.
    *keep_shape* weighs the squared rotation, stretch and shear, so a section
    does not twist onto a plane it does not belong to. *scale* is the size the
    section is held near, relative to its physical size (tissue that shrank in
    processing is below 1); *keep_scale* weighs the squared log of the fitted
    scale over it, so a section is not shrunk onto a smaller plane. *turns_deg*
    are the rotations each pair starts from, the lowest loss kept.
    *centre_step_px* is the native-pixel step of the
    grid the brain's centre at a plane is measured on. A batch takes as many
    pairs as fit in one GPU fit's share of memory
    (:data:`~langslice.runtime.gpu.GIB_PER_GPU_FIT`) at *bytes_per_pair_pixel*
    (measured: the default loss peaks near 115 bytes per pixel of a pair),
    at most *max_pairs_per_batch*."""

    iterations: int = 120
    rate_shift_px: float = 1.5
    rate_shape: float = 0.02
    keep_shape: float = 3.0
    scale: float = 1.0
    keep_scale: float = 10.0
    turns_deg: tuple[float, ...] = (0.0,)
    centre_step_px: int = 4
    template_weight: float = 0.3
    bytes_per_pair_pixel: int = 130
    max_pairs_per_batch: int = 4096


SEARCH = SearchSettings()


def default_loss(sample: AtlasSample, images: PairImages) -> torch.Tensor:
    """``(m,)``: :func:`~losses.outline` plus ``template_weight`` times one
    minus the high-passed :func:`~losses.correlation` of the stain with the
    atlas template inside the tissue. Needs a sampler made with
    ``images=("template",)``."""
    inside = sample.inside[:, None]
    template = sample["template"][:, None]
    reference = images.once(
        "template_contrast",
        lambda: losses.CorrelationReference(
            images.stain, images.tissue * images.valid, blurs=(1, 3), high_pass=9
        ),
    )
    outline = losses.outline(inside, images.tissue, images.background)
    return outline + SEARCH.template_weight * (1.0 - reference.correlation(template))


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

    def proposals(self, choice: Any = None, *, note: str = "") -> list[Proposal]:
        """Two proposals per section, its position then its in-plane
        transform, at candidate ``choice[i]`` (default :meth:`best`), the
        transform held at its plane:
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


@dataclass(frozen=True)
class _Centres:
    """``planes`` is how many planes' brain centres one pass measures."""

    planes: int = 256


CENTRES = _Centres()


def _brain_centres(
    frame: PlaneFrame, sampler: AtlasSampler, to_um: torch.Tensor, step: int
) -> torch.Tensor:
    """``(m, 2)``: the centre of the brain's cut, native pixels, at each of
    the ``m`` planes *to_um*, measured on a grid of *step* native pixels."""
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
    """One set of candidates of a batched search: ``(n, D)`` planes and the
    size the sections are held near there."""

    position: torch.Tensor
    pitch: torch.Tensor
    yaw: torch.Tensor
    scale: float


def _plan(
    n: int, device: Any, positions_mm: Any, pitch_deg: Any, yaw_deg: Any, scale: float
) -> _Plan:
    """The candidates *positions_mm*, *pitch_deg*, *yaw_deg* (as
    :func:`fit_at_planes` takes them) for *n* sections at *scale*."""
    position = _grid(positions_mm, n, device)
    candidates = position.shape[1]
    pitch = _grid(pitch_deg, n, device).expand(n, candidates)
    yaw = _grid(yaw_deg, n, device).expand(n, candidates)
    return _Plan(position, pitch, yaw, float(scale))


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
    settings: SearchSettings = SEARCH,
) -> CandidateFits:
    """Fit every section of *sections* (read as *images*, in the same order) at
    every candidate plane, on *sampler*'s device (module text).

    Parameters
    ----------
    positions_mm, pitch_deg, yaw_deg
        The candidates: each a number, ``(D,)`` (the same for every section) or
        ``(n, D)`` (each section its own), broadcast together. Many cutting
        angles are tried in one call by giving each candidate its own: tile the
        positions and repeat the angles along ``D``.
    loss
        ``loss(sample, pair_images) -> (m,)`` for a batch of ``m`` pairs; the
        sample is read at the pairs' pixels, shaped ``(m, H, W)``.
    shear
        Also fit a shear (an affine instead of a stretched similarity).
    pairs_per_batch
        How many pairs one descent runs at once; None fits as many as one
        GPU fit's share of memory holds (:class:`SearchSettings`).
    settings
        The descent and its priors (:class:`SearchSettings`): the size the
        sections are held near, how hard, and the rotations tried.
    """
    plan = _plan(len(sections), sampler.device, positions_mm, pitch_deg, yaw_deg, settings.scale)
    return _fit(sections, images, sampler, [plan], loss, shear, pairs_per_batch, settings)[0]


def _fit(
    sections: Sequence[Section],
    images: StackImages,
    sampler: AtlasSampler,
    plans: Sequence[_Plan],
    loss: Loss,
    shear: bool,
    pairs_per_batch: int | None,
    settings: SearchSettings,
) -> list[CandidateFits]:
    """Every section at every candidate of every plan, as one queue of
    batches: the plans' planes side by side along the candidates, each
    plane's brain centre measured once for all the sections."""
    device = sampler.device
    n = len(sections)
    frame = PlaneFrame.of(sections[0].plane.atlas, sections[0].plane.plane)
    position = torch.cat([plan.position for plan in plans], dim=1)
    pitch = torch.cat([plan.pitch for plan in plans], dim=1)
    yaw = torch.cat([plan.yaw for plan in plans], dim=1)
    widths = [int(plan.position.shape[1]) for plan in plans]
    candidates = sum(widths)
    scale_of = np.repeat([plan.scale for plan in plans], widths)
    linear = np.stack([section.fit_to_native for section in sections])
    held = torch.as_tensor(linear, dtype=torch.float32).to(device)
    physical = np.array(
        [
            section.fit_um_per_px / float(np.sqrt(np.prod(section.plane.px_um)))
            for section in sections
        ]
    )
    held_size = np.sqrt(np.abs(np.linalg.det(linear[:, :, :2])))
    size_start = torch.as_tensor(
        np.log(scale_of[None, :] * (physical / held_size)[:, None]), dtype=torch.float32
    ).to(device)
    stack = PairImages(
        stain=images.stain.to(device),
        tissue=images.tissue.to(device),
        background=images.background.to(device),
        valid=images.valid.to(device),
    )
    fit_xy = images.fit_xy.to(device)
    centres = (stack.tissue[:, 0, ..., None] * fit_xy).sum(dim=(1, 2)) / stack.tissue.sum(
        dim=(1, 2, 3)
    )[:, None].clamp_min(1e-6)
    out_loss = np.full((n, candidates), np.inf, np.float64)
    out_linear = np.zeros((n, candidates, 2, 3), np.float64)
    if pairs_per_batch is None:
        pixels = int(images.stain.shape[-1]) * int(images.stain.shape[-2])
        budget = GIB_PER_GPU_FIT * 2**30
        pairs_per_batch = int(budget // max(1, pixels * settings.bytes_per_pair_pixel))
        pairs_per_batch = max(1, min(settings.max_pairs_per_batch, pairs_per_batch))
    turns = np.radians(np.asarray(settings.turns_deg, dtype=np.float64))
    rows_all, cols_all, turns_all = (
        part.reshape(-1)
        for part in np.meshgrid(
            np.arange(n), np.arange(candidates), np.arange(len(turns)), indexing="ij"
        )
    )
    with gpu_turn(device):
        planes, plane_of = torch.unique(
            torch.stack([position.reshape(-1), pitch.reshape(-1), yaw.reshape(-1)], dim=-1),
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
        plane_of = plane_of.reshape(n, candidates)
        for start in range(0, len(rows_all), pairs_per_batch):
            rows_np = rows_all[start : start + pairs_per_batch]
            cols_np = cols_all[start : start + pairs_per_batch]
            turn_np = turns[turns_all[start : start + pairs_per_batch]]
            rows = torch.as_tensor(rows_np, device=device)
            cols = torch.as_tensor(cols_np, device=device)
            fitted, reached = _descend(
                _Pairs(
                    frame=frame,
                    sampler=sampler,
                    images=PairImages(
                        stain=stack.stain[rows],
                        tissue=stack.tissue[rows],
                        background=stack.background[rows],
                        valid=stack.valid[rows],
                    ),
                    fit_xy=fit_xy[rows],
                    held=held[rows],
                    centre=centres[rows],
                    brain=brain[plane_of[rows, cols]],
                    plane=(position[rows, cols], pitch[rows, cols], yaw[rows, cols]),
                    size_start=size_start[rows, cols],
                    turn_start=torch.as_tensor(turn_np, dtype=torch.float32, device=device),
                ),
                loss,
                shear,
                settings,
            )
            better = reached < out_loss[rows_np, cols_np]
            out_loss[rows_np[better], cols_np[better]] = reached[better]
            out_linear[rows_np[better], cols_np[better]] = fitted[better]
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
                linear=out_linear[:, low:high],
            )
        )
    return found


@dataclass(frozen=True)
class _Pairs:
    """One batch of (section, candidate) pairs and where their descent starts:
    the sections' images, fit-grid positions, held maps and tissue centres,
    the brain's centre at each pair's plane (native pixels), the planes, the
    log scale each starts at (its held size) and the rotation (radians)."""

    frame: PlaneFrame
    sampler: AtlasSampler
    images: PairImages
    fit_xy: torch.Tensor
    held: torch.Tensor
    centre: torch.Tensor
    brain: torch.Tensor
    plane: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    size_start: torch.Tensor
    turn_start: torch.Tensor


def _descend(
    batch: _Pairs, loss: Loss, shear: bool, settings: SearchSettings
) -> tuple[np.ndarray, np.ndarray]:
    """``(m, 2, 3)`` fitted maps and ``(m,)`` losses of one batch of pairs.

    A pair's fit-grid pixel goes through its move, its held map, its plane and
    the sampler's normalization: one affine per pair, composed on the
    ``(m, 3, 2)`` matrices each step, so each pixel's grid point costs two
    multiply-adds."""
    sampler, held, centre = batch.sampler, batch.held, batch.centre
    device = sampler.device
    m = int(held.shape[0])
    to_um = plane_to_um(batch.frame, *batch.plane)
    matrix, offset = held[:, :, :2], held[:, :, 2]
    to_grid = sampler.to_grid
    plane_grid = to_grid[:, :3] @ to_um
    fit_grid = plane_grid[:, :, :2] @ matrix
    grid_offset = (plane_grid[:, :, :2] @ offset[..., None])[..., 0] + plane_grid[:, :, 2]
    grid_offset = grid_offset + to_grid[:, 3]
    with torch.no_grad():
        start = torch.linalg.solve(matrix, (batch.brain - offset)[..., None])[..., 0] - centre
    turn = batch.turn_start.clone().requires_grad_(True)
    scale = batch.size_start.clone().requires_grad_(True)
    stretch = torch.zeros(m, device=device, requires_grad=True)
    skew = torch.zeros(m, device=device, requires_grad=shear)
    shift = start.clone().requires_grad_(True)
    shape_parts = [turn, scale, stretch] + ([skew] if shear else [])
    on_gpu = device.type == "cuda"
    optimizer = torch.optim.Adam(
        [
            {"params": shape_parts, "lr": settings.rate_shape},
            {"params": [shift], "lr": settings.rate_shift_px},
        ],
        fused=on_gpu,
        capturable=on_gpu,
    )
    relative = batch.fit_xy - centre[:, None, None, :]
    across, down = relative[..., :1], relative[..., 1:]

    def evaluate() -> tuple[torch.Tensor, torch.Tensor]:
        move = _move(turn, scale, stretch, skew)
        pixel = fit_grid @ move
        moved = (fit_grid @ (centre + shift)[..., None])[..., 0] + grid_offset
        grid = torch.addcmul(
            torch.addcmul(moved[:, None, None, :], across, pixel[:, None, None, :, 0]),
            down,
            pixel[:, None, None, :, 1],
        )
        sample = sampler.at_grid(grid)
        bent = (turn - batch.turn_start).square() + stretch.square() + skew.square()
        sized = (scale - batch.size_start).square()
        keep = settings.keep_shape * bent + settings.keep_scale * sized
        return loss(sample, batch.images) + keep, move

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        evaluate()[0].sum().backward()
        optimizer.step()

    _run_steps(step, settings.iterations, device, loss is default_loss)
    with torch.no_grad():
        value, move = evaluate()
    with torch.no_grad():
        in_fit = torch.cat(
            [move, (centre + shift - (move @ centre[..., None])[..., 0])[..., None]], -1
        )
        bottom = torch.tensor([0.0, 0.0, 1.0], device=device).expand(m, 1, 3)
        square = torch.cat([in_fit, bottom], dim=1)
        fitted = held @ square
    return fitted.cpu().numpy().astype(np.float64), value.detach().cpu().numpy()


@dataclass(frozen=True)
class _Graphing:
    """A descent with :func:`default_loss` on a GPU runs its first
    *warmup_steps* steps one kernel at a time (what a CUDA graph needs before
    capture), then the rest as one captured graph per step: a step is some
    hundreds of small kernels, and on a GPU that other processes share each
    launch waits its turn, so one launch per step is most of the speed there.
    A script's own loss runs one kernel at a time: a loss that reads a value
    back to the host cannot be captured, and a failed capture leaves the
    device in error."""

    warmup_steps: int = 3


GRAPHING = _Graphing()


def _run_steps(step: Callable[[], None], count: int, device: torch.device, graphed: bool) -> None:
    """Run *step* *count* times; *graphed* on a GPU, as a replayed CUDA graph
    after the warmup (:class:`_Graphing`)."""
    if device.type != "cuda" or not graphed:
        for _ in range(count):
            step()
        return
    main = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        warmup = min(count, GRAPHING.warmup_steps)
        for _ in range(warmup):
            step()
    main.wait_stream(side)
    if count <= warmup:
        return
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        step()
    for _ in range(count - warmup):
        graph.replay()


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
    are the caller's to know."""
    table = np.asarray(cost, dtype=np.float64)
    n, count = table.shape
    places = np.broadcast_to(np.asarray(positions_mm, dtype=np.float64), (n, count))
    sign = -1.0 if descending else 1.0
    steps = (
        None
        if spacing_mm is None
        else np.broadcast_to(np.asarray(spacing_mm, dtype=np.float64), (max(n - 1, 0),))
    )
    total = table[0].copy()
    back = np.zeros((n, count), dtype=np.int64)
    for i in range(1, n):
        step = sign * (places[i][None, :] - places[i - 1][:, None])
        joined = np.where(step > 0, total[:, None], np.inf)
        if steps is not None:
            wanted = steps[i - 1]
            joined = joined + spacing_weight * np.square((step - wanted) / wanted)
        back[i] = np.argmin(joined, axis=0)
        total = joined[back[i], np.arange(count)] + table[i]
    if not np.isfinite(total).any():
        raise ValueError("no candidates put the sections in order")
    chosen = np.zeros(n, dtype=np.int64)
    chosen[-1] = int(np.argmin(total))
    for i in range(n - 1, 0, -1):
        chosen[i - 1] = back[i, chosen[i]]
    return chosen


@dataclass(frozen=True)
class DepthSearchSettings:
    """How :func:`search_depths` finds the stack's size: the coarse *scales*
    tried first, then *refine_step* either side of the best, each a full
    :func:`fit_at_planes` at that size held hard (*keep_scale*); the size whose
    ordered choice costs least is the stack's (sections of one brain shrank or
    swelled together, so a single size tells planes apart that a free size
    per section does not). *spacing_weight* weighs the spacing prior."""

    scales: tuple[float, ...] = (0.9, 1.0, 1.1, 1.2, 1.3)
    refine_step: float = 0.05
    keep_scale: float = 10.0
    spacing_weight: float = 0.3


DEPTH_SEARCH = DepthSearchSettings()


@dataclass
class DepthSearch:
    """What :func:`search_depths` found.

    Attributes
    ----------
    scales, totals
        Each size tried and the cost of its ordered choice (lower is better).
    fits
        Each size's :class:`CandidateFits`, in the order of *scales*.
    scale
        The size kept: the stack's tissue size over its physical size.
    choice
        ``(n,)``: each section's candidate at that size, in cutting order.
    """

    scales: list[float]
    totals: list[float]
    fits: list[CandidateFits]
    scale: float
    choice: np.ndarray

    @property
    def kept(self) -> CandidateFits:
        """The :class:`CandidateFits` at the kept size."""
        return self.fits[self.scales.index(self.scale)]

    @property
    def positions_mm(self) -> np.ndarray:
        """``(n,)``: each section's chosen position."""
        fits = self.kept
        return fits.positions_mm[np.arange(len(self.choice)), self.choice]

    def proposals(self, *, note: str = "") -> list[Proposal]:
        """Each section's position and transform at the chosen candidate
        (:meth:`CandidateFits.proposals`)."""
        return self.kept.proposals(self.choice, note=note or "depth search")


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
    loss: Loss = default_loss,
    settings: SearchSettings = SEARCH,
    search: DepthSearchSettings = DEPTH_SEARCH,
) -> DepthSearch:
    """Where each section of a stack lies along the slicing axis: every
    section fitted at every candidate position (:func:`fit_at_planes`) at a
    few stack sizes, one candidate per section kept in cutting order
    (:func:`ordered_choice`, with *spacing_mm* the expected step, one number
    or one per step), and the size whose choice costs least kept
    (:class:`DepthSearchSettings`). *sections* are in cutting order (rising
    positions, falling with *descending*). The angles are the caller's; to
    compare several pitch and yaw pairs, :func:`search_angles` runs them all
    in one batched search. On the four thesis
    brains of 2026-12-11 (three rats and a P21 mouse, coronal, candidates over
    the whole atlas) it put the median section 0.11 to 0.54 mm from the
    curators' depth, where one free size per section put it 0.7 to 2 mm off."""
    found = search_angles(
        sections,
        images,
        sampler,
        positions_mm=positions_mm,
        angles=[(pitch_deg, yaw_deg)],
        spacing_mm=spacing_mm,
        descending=descending,
        loss=loss,
        settings=settings,
        search=search,
    )
    return found.searches[0]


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
    """

    angles: list[tuple[Any, Any]]
    searches: list[DepthSearch]
    totals: list[float]
    best: int

    @property
    def kept(self) -> DepthSearch:
        """The :class:`DepthSearch` of the best pair."""
        return self.searches[self.best]


def search_angles(
    sections: Sequence[Section],
    images: StackImages,
    sampler: AtlasSampler,
    *,
    positions_mm: Any,
    angles: Sequence[tuple[Any, Any]],
    spacing_mm: Any = None,
    descending: bool = False,
    loss: Loss = default_loss,
    settings: SearchSettings = SEARCH,
    search: DepthSearchSettings = DEPTH_SEARCH,
) -> AngleSearch:
    """:func:`search_depths` at every ``(pitch, yaw)`` of *angles* (each a
    number, or per candidate as :func:`fit_at_planes` takes them), as one
    batched search: every angle's sizes run in one queue of batches, then
    every angle's refinement in a second, so a sweep of angles costs one
    call, not one per angle. The angles whose ordered choice costs least are
    :attr:`AngleSearch.best`; each angle's result equals what
    :func:`search_depths` returns at it."""
    n = len(sections)
    device = sampler.device
    tried: list[dict[float, tuple[float, CandidateFits, np.ndarray]]] = [{} for _ in angles]

    def run(wanted: list[tuple[int, float]]) -> None:
        plans = [
            _plan(n, device, positions_mm, angles[a][0], angles[a][1], scale) for a, scale in wanted
        ]
        if not plans:
            return
        held = replace(settings, keep_scale=search.keep_scale)
        found = _fit(sections, images, sampler, plans, loss, False, None, held)
        for (a, scale), fits in zip(wanted, found, strict=True):
            choice = ordered_choice(
                fits.loss,
                fits.positions_mm,
                spacing_mm=spacing_mm,
                spacing_weight=search.spacing_weight,
                descending=descending,
            )
            total = float(fits.loss[np.arange(len(choice)), choice].sum())
            tried[a][scale] = (total, fits, choice)

    def fresh(a: int, scales: Sequence[float]) -> list[tuple[int, float]]:
        keys = []
        for scale in scales:
            key = round(float(scale), 4)
            if key > 0 and key not in tried[a] and (a, key) not in keys:
                keys.append((a, key))
        return keys

    run([pair for a in range(len(angles)) for pair in fresh(a, search.scales)])
    refine = []
    for a in range(len(angles)):
        coarse = min(tried[a], key=lambda key: tried[a][key][0])
        refine += fresh(a, (coarse - search.refine_step, coarse + search.refine_step))
    run(refine)
    searches = []
    for table in tried:
        order = sorted(table)
        kept = min(order, key=lambda key: table[key][0])
        searches.append(
            DepthSearch(
                scales=order,
                totals=[table[key][0] for key in order],
                fits=[table[key][1] for key in order],
                scale=kept,
                choice=table[kept][2],
            )
        )
    totals = [min(found.totals) for found in searches]
    return AngleSearch(
        angles=list(angles),
        searches=searches,
        totals=totals,
        best=int(np.argmin(totals)),
    )
