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

import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, TypeVar

import numpy as np
import torch

from langslice.core.refusal import RefusalCode, Refused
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
    *rate_shape* for the rotation (radians), log scale, stretch and shear,
    each rate falling on a cosine to *final_rate_share* of itself by the last
    step, with Adam's *adam_eps* (a gradient near zero takes a step in
    proportion, not one of the whole rate in either direction); each pair
    answers its best step, not its last. A constant rate with a tiny eps let
    float noise of one part in ten million (a reduction summed in another
    order in a batch of another size) grow into different answers for 9% of
    pairs by step 120.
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
    final_rate_share: float = 0.05
    adam_eps: float = 1e-4
    keep_shape: float = 3.0
    scale: float = 1.0
    keep_scale: float = 10.0
    turns_deg: tuple[float, ...] = (0.0,)
    centre_step_px: int = 4
    template_weight: float = 0.3
    bytes_per_pair_pixel: int = 130
    max_pairs_per_batch: int = 4096


SEARCH = SearchSettings()


@dataclass(frozen=True)
class WholeSection:
    """The term :func:`default_loss` reads with no mask given: *weight* times
    one minus the stain's correlation with the template over every observed
    pixel, the mean over Gaussian-box *blurs* (pixels) so the brain's edge on
    its ground and its larger parts count beside the fine contrast."""

    weight: float = 1.0
    blurs: tuple[int, ...] = (1, 3, 9)


WHOLE = WholeSection()


def default_loss(sample: AtlasSample, images: PairImages) -> torch.Tensor:
    """``(m,)``: how badly the atlas template explains the section, plus
    ``template_weight`` times one minus the high-passed
    :func:`~losses.correlation` of the stain with the template (the inner
    contrast). With no mask given (``images.masked`` False) the first term is
    one minus the stain's :func:`~losses.correlation` with the template over
    every observed pixel, whose brain-on-ground edge carries the outline, and
    no tissue is cut; with the caller's tissue it is :func:`~losses.outline`
    on that tissue, and the inner contrast is read inside it. Needs a sampler
    made with ``images=("template",)``."""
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
    linear: np.ndarray
    digests: dict[str, str] = field(default_factory=dict[str, str])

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
            digest = self.digests.get(section.id)
            made.append(section.placed_at(position, digest=digest))
            made.append(
                section.transform_from(
                    self.linear[i, k],
                    note=label,
                    position_mm=position,
                    angles=angles,
                    digest=digest,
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
    """One set of candidates of a batched search: ``(n, D)`` planes, the
    size the sections are held near there, when not all of them the
    ``(n, D)`` pairs to fit (the rest keep an infinite loss) and, for a pass
    that refines another, the ``(n, D, 2, 3)`` maps each pair starts from
    (an earlier pass's fits) in place of the tissue's centre on the brain's."""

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
    """The candidates *positions_mm*, *pitch_deg*, *yaw_deg* (as
    :func:`fit_at_planes` takes them) for *n* sections at *scale*, only the
    pairs *kept* when given, each from its map in *start* when given."""
    position = _grid(positions_mm, n, device)
    candidates = position.shape[1]
    pitch = _grid(pitch_deg, n, device).expand(n, candidates)
    yaw = _grid(yaw_deg, n, device).expand(n, candidates)
    return _Plan(position, pitch, yaw, float(scale), kept, start)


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
    start: Any = None,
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
    start
        ``(n, D, 2, 3)`` maps each pair starts from (the ``linear`` of an
        earlier :class:`CandidateFits` on the same candidates, at coarser
        images, say), where they lie in place of the tissue's centre on the
        brain's, sized to the prior as every pair is; a pair whose map is all
        zero starts on the centre.
    """
    plan = _plan(
        len(sections),
        sampler.device,
        positions_mm,
        pitch_deg,
        yaw_deg,
        settings.scale,
        None,
        None if start is None else np.asarray(start, dtype=np.float64),
    )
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
    label: str = "fit_at_planes",
) -> list[CandidateFits]:
    """Every section at every candidate of every plan, as one queue of
    batches: the plans' planes side by side along the candidates, each
    plane's brain centre measured once for all the sections; its progress
    told under *label* (:class:`_Teller`)."""
    device = sampler.device
    n = len(sections)
    frame = PlaneFrame.of(sections[0].plane.atlas, sections[0].plane.plane)
    position = torch.cat([plan.position for plan in plans], dim=1)
    pitch = torch.cat([plan.pitch for plan in plans], dim=1)
    yaw = torch.cat([plan.yaw for plan in plans], dim=1)
    widths = [int(plan.position.shape[1]) for plan in plans]
    candidates = sum(widths)
    scale_of = np.repeat([plan.scale for plan in plans], widths)
    own = np.stack([section.fit_to_native for section in sections])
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
        [
            section.fit_um_per_px / float(np.sqrt(np.prod(section.plane.px_um)))
            for section in sections
        ]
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

        def batch(low: int, high: int) -> _Pairs:
            rows = torch.as_tensor(rows_all[low:high], device=device)
            cols = torch.as_tensor(cols_all[low:high], device=device)
            return _Pairs(
                frame=frame,
                sampler=sampler,
                images=PairImages(
                    stain=stack.stain[rows],
                    tissue=stack.tissue[rows],
                    background=stack.background[rows],
                    valid=stack.valid[rows],
                    masked=stack.masked,
                    settings=settings,
                ),
                fit_xy=fit_xy[rows],
                held=held[rows, cols],
                centre=centres[rows],
                brain=brain[plane_of[rows, cols]],
                warm=starts_warm[rows, cols],
                plane=(position[rows, cols], pitch[rows, cols], yaw[rows, cols]),
                size_start=size_start[rows, cols],
                turn_start=torch.as_tensor(
                    turns[turns_all[low:high]], dtype=torch.float32, device=device
                ),
            )

        probed = min(PROBE.pairs, len(rows_all))
        per_pair = _probe(batch(0, probed), batch(0, 1), loss, shear, settings) if probed else None
        if pairs_per_batch is None:
            pixels = int(images.stain.shape[-1]) * int(images.stain.shape[-2])
            budget = GIB_PER_GPU_FIT * 2**30
            bytes_each = per_pair or pixels * settings.bytes_per_pair_pixel
            pairs_per_batch = int(budget // max(1, bytes_each))
            pairs_per_batch = max(1, min(settings.max_pairs_per_batch, pairs_per_batch))
        teller = _Teller.start(
            label,
            len(rows_all),
            n,
            images.um_per_px,
            -(-len(rows_all) // pairs_per_batch),
            settings.iterations,
        )
        for start in range(0, len(rows_all), pairs_per_batch):
            rows_np = rows_all[start : start + pairs_per_batch]
            cols_np = cols_all[start : start + pairs_per_batch]
            fitted, reached = _descend(
                batch(start, start + pairs_per_batch), loss, shear, settings, teller.step
            )
            teller.batch_done()
            order = np.lexsort((reached, cols_np, rows_np))
            first = np.ones(len(order), dtype=bool)
            first[1:] = (np.diff(rows_np[order]) != 0) | (np.diff(cols_np[order]) != 0)
            pick = order[first]
            won = pick[reached[pick] < out_loss[rows_np[pick], cols_np[pick]]]
            out_loss[rows_np[won], cols_np[won]] = reached[won]
            out_linear[rows_np[won], cols_np[won]] = fitted[won]
        teller.end()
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
                digests=dict(images.digests),
            )
        )
    return found


@dataclass(frozen=True)
class _Telling:
    """A search tells its progress on standard error (flushed at once, so a
    log or a waiting agent sees it): a first line for a fit of more than one
    batch or of more than *quiet_s*, then a line at most every *every_s*,
    with the batch and step and the time left at the pace so far, and a
    last line. A search that says nothing for many minutes reads as stuck,
    and round 3's agents killed searches that were only slow."""

    every_s: float = 20.0
    quiet_s: float = 20.0


TELLING = _Telling()


@dataclass
class _Teller:
    """The progress of one :func:`_fit` (:class:`_Telling`)."""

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
        """A teller for *pairs* pairs of *sections* sections at *um* per
        pixel in *batches* batches of *steps* steps."""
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
        """Write *line* and note that this fit has spoken."""
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
        self.spoke = True
        self.last = time.monotonic()

    def step(self, k: int) -> None:
        """Step *k* of the batch under way is about to run."""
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
        """A batch has ended."""
        self.done += 1

    def end(self) -> None:
        """The fit has ended: a last line when it spoke before."""
        if self.spoke:
            self.say(
                f"[stackfit] {self.label}: done, {self.batches} batch"
                f"{'es' if self.batches != 1 else ''} in {time.monotonic() - self.started:.0f} s"
            )


@dataclass(frozen=True)
class _Probe:
    """Before its batches, a search runs one step of its descent on *pairs*
    pairs and on the first of them alone. A loss whose value for a pair is
    not that pair's own (not ``(m,)``, or changed by the batch it is in, as an
    ``(m, H, W)`` channel times an ``(m, 1, H, W)`` image is, which also
    takes the batch's size times the memory) is refused there, before a
    full batch. On a GPU the step's peak memory, *margin* times, sizes the
    batches: a loss of the script's own may need far more than
    :func:`default_loss`. *rtol* and *atol* are how near the lone pair's value
    must come."""

    pairs: int = 16
    margin: float = 1.25
    rtol: float = 1e-3
    atol: float = 1e-5


PROBE = _Probe()


def _probe(
    batch: _Pairs, alone: _Pairs, loss: Loss, shear: bool, settings: SearchSettings
) -> int | None:
    """The bytes each pair beyond the first of *batch*'s descent adds on the
    GPU (None off it); ``Refused`` ``BAD_ARGUMENT`` when *loss* does not give
    each pair a value of its own (*alone* is *batch*'s first pair by
    itself)."""
    m = int(batch.held.shape[0])
    one_step = replace(settings, iterations=1)
    together, many = _peak(batch, loss, shear, one_step)
    if together.shape != (m,):
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            f"the loss gave a value of shape {together.shape} for {m} pairs; it gives one "
            f"value per pair, ({m},){PROBE_HINT}",
        )
    single, one = _peak(alone, loss, shear, one_step)
    if not np.allclose(together[0], single[0], rtol=PROBE.rtol, atol=PROBE.atol):
        raise Refused(
            RefusalCode.BAD_ARGUMENT,
            f"the loss of a pair changes with the other pairs of its batch ({single[0]:.6g} "
            f"alone, {together[0]:.6g} among {m}): each pair's value comes from its own "
            f"images and sample only{PROBE_HINT}",
        )
    if batch.sampler.device.type != "cuda":
        return None
    each = (many - one) / (m - 1) if m > 1 else many
    return int(PROBE.margin * max(each, 1))


def _peak(
    batch: _Pairs, loss: Loss, shear: bool, settings: SearchSettings
) -> tuple[np.ndarray, int]:
    """*batch*'s losses after its descent and, on a GPU, the most memory
    the descent added at once (0 off it)."""
    device = batch.sampler.device
    if device.type != "cuda":
        return _descend(batch, loss, shear, settings)[1], 0
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    reached = _descend(batch, loss, shear, settings)[1]
    torch.cuda.synchronize(device)
    return reached, int(torch.cuda.max_memory_allocated(device) - before)


PROBE_HINT = (
    ": the pair images are (m, 1, H, W) and the sample's channels (m, H, W), so a "
    "channel takes [:, None] before it meets an image"
)


@dataclass(frozen=True)
class _Pairs:
    """One batch of (section, candidate) pairs and where their descent starts:
    the sections' images, fit-grid positions, held maps and tissue centres,
    the brain's centre at each pair's plane (native pixels), which pairs
    start warm (from their held map where it lies, not moved onto the brain's
    centre; sized to the prior like every pair, which on four brains fitted
    better than keeping the earlier pass's size), the planes, the log scale
    each starts at and is held near (from its held size) and the rotation
    (radians)."""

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


def _descend(
    batch: _Pairs,
    loss: Loss,
    shear: bool,
    settings: SearchSettings,
    told: Callable[[int], None] | None = None,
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

    def keep_best(value: torch.Tensor) -> None:
        better = value < best
        best.copy_(torch.where(better, value, best))
        for part, kept in zip(parts, best_parts, strict=True):
            chosen = better.reshape(-1, *([1] * (part.dim() - 1)))
            kept.copy_(torch.where(chosen, part.detach(), kept))

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        value = evaluate()[0]
        with torch.no_grad():
            keep_best(value.detach())
        value.sum().backward()
        optimizer.step()

    def at_step(k: int) -> None:
        if told is not None:
            told(k)
        share = _cosine(k, settings.iterations, settings.final_rate_share)
        for group, rate, held_rate in zip(optimizer.param_groups, rates, held_rates, strict=True):
            if isinstance(held_rate, torch.Tensor):
                held_rate.fill_(rate * share)
            else:
                group["lr"] = rate * share

    _run_steps(step, settings.iterations, device, loss is default_loss, at_step)
    with torch.no_grad():
        keep_best(evaluate()[0])
        for part, kept in zip(parts, best_parts, strict=True):
            part.copy_(kept)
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


def _run_steps(
    step: Callable[[], None],
    count: int,
    device: torch.device,
    graphed: bool,
    before: Callable[[int], None],
) -> None:
    """Run *step* *count* times, ``before(k)`` ahead of step ``k``; *graphed*
    on a GPU, as a replayed CUDA graph after the warmup (:class:`_Graphing`):
    what ``before`` changes in place (a rate held as a tensor) the replays
    read."""
    if device.type != "cuda" or not graphed:
        for k in range(count):
            before(k)
            step()
        return
    main = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device)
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


def _cosine(k: int, count: int, floor: float) -> float:
    """The share of its rate step *k* of *count* takes: 1 at the first, a
    cosine down to *floor* at the last."""
    if count <= 1:
        return 1.0
    return floor + (1.0 - floor) * 0.5 * (1.0 + float(np.cos(np.pi * k / (count - 1))))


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
    step (infinite out of order). Sizes and angles compare by it, so a size
    that bends the stack's spacing to fit its outlines pays for it."""
    table, links = _ordered_links(cost, positions_mm, spacing_mm, spacing_weight, descending)
    picked = np.asarray(choice, dtype=np.int64)
    total = float(table[np.arange(len(picked)), picked].sum())
    for i in range(1, len(picked)):
        total += float(links(i)[picked[i - 1], picked[i]])
    return total


def _ordered_links(
    cost: Any, positions_mm: Any, spacing_mm: Any, spacing_weight: float, descending: bool
) -> tuple[np.ndarray, Callable[[int], np.ndarray]]:
    """The cost table of :func:`ordered_choice` and, for each section ``i``
    from 1, the ``(D, D)`` cost of stepping from candidate ``k`` of section
    ``i - 1`` to candidate ``k'`` of section ``i`` (infinite out of order)."""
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
    where no ordered path passes. A candidate whose slack is small is one the
    stack's order could still pick when its cost changes a little, however
    it ranks among its own section's candidates."""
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


@dataclass(frozen=True)
class DepthSearchSettings:
    """How :func:`search_depths` finds the stack's size and depths.

    Every section is fitted at every candidate at the sizes *scales*, held
    hard (*keep_scale*), with the images read at *coarse_um* per pixel; when
    the best size is the first or last, the sizes go on one grid step
    further that way, up to *extend* times within *scale_limits*; then
    *refine_step* either side of the best. One candidate per section is kept
    in cutting order (:func:`ordered_choice`, *spacing_weight* on the spacing
    prior). Then, at the caller's own pixel size, the best size and the one
    *refine_step* either side are fitted again, each only at the candidates
    its coarse ordered path could still take: those within *window_mm* of the
    path and those whose :func:`ordered_slack` is under *slack* per section
    (at least *slack_floor*), at most *most_kept* per section. The size whose
    ordered choice costs least at the caller's pixel size is the stack's
    (sections of one brain shrank or swelled together, so a single size tells
    planes apart that a free size per section does not). With *coarse_um*
    None, or images already that coarse, the first pass is the only one.

    :func:`search_angles` runs that search at one angle, then fits every
    other angle at its size, at the candidates within *angle_window_mm* of
    its path: a few degrees of tilt moves a section's best depth by much less
    than that, so the stack's depths and size need not be found again per
    angle."""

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


DEPTH_SEARCH = DepthSearchSettings()


@dataclass(frozen=True)
class _CoarseRead:
    """Images finer than *share* of ``coarse_um`` get a coarse first pass."""

    share: float = 0.85


COARSE_READ = _CoarseRead()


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
    """

    scales: list[float]
    totals: list[float]
    fits: list[CandidateFits]
    scale: float
    choice: np.ndarray
    coarse_scales: list[float] = field(default_factory=list[float])
    coarse_totals: list[float] = field(default_factory=list[float])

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
    few stack sizes on coarse images, one candidate per section kept in
    cutting order (:func:`ordered_choice`, with *spacing_mm* the expected
    step, one number or one per step), then the best sizes fitted again at
    *images*' own pixel size near the coarse ordered path, and the size whose
    choice costs least kept (:class:`DepthSearchSettings`). *sections* are in
    cutting order (rising positions, falling with *descending*). The angles
    are the caller's; to compare several pitch and yaw pairs,
    :func:`search_angles` runs them all in one batched search. On the four
    thesis brains of 2026-12-11 (three rats and a P21 mouse, coronal,
    candidates over the whole atlas) it put the median section 0.11 to 0.54
    mm from the curators' depth, where one free size per section put it 0.7
    to 2 mm off. *positions_mm* may be each section's own, ``(n, D)``: on the
    four brains of round 4 (2026-12-13, four agents sharing one GPU),
    candidates around a placement the agent read from the anatomy took a
    minute or two, where candidates over the whole axis took half an hour or
    more."""
    found = _search_each(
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
    reference
        The index of the pair the depths were searched at (the one nearest
        the middle of *angles*); every pair was then fitted near its path.
    """

    angles: list[tuple[Any, Any]]
    searches: list[DepthSearch]
    totals: list[float]
    best: int
    reference: int = 0

    @property
    def kept(self) -> DepthSearch:
        """The :class:`DepthSearch` of the best pair."""
        return self.searches[self.best]


_Tried = dict[float, tuple[float, CandidateFits, np.ndarray]]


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
    """The stack's depths at many ``(pitch, yaw)`` pairs (each a number, or
    per candidate as :func:`fit_at_planes` takes them), the pairs compared
    by the cost of their ordered choice (:func:`ordered_cost`).
    :func:`search_depths` runs once, at the pair nearest the middle of
    *angles* (:attr:`AngleSearch.reference`); then every pair, that one too,
    is fitted in one batched pass at the images' own pixel size, only at the
    candidates within ``search.angle_window_mm`` of that path, each starting
    from the map found there, at the size found there and one
    ``refine_step`` either side, and a pair's size goes on outward while its
    best is the last one tried (:class:`DepthSearchSettings`): every pair is
    fitted the same way, so their totals compare. A sweep of angles so costs about
    one depth search, not one per angle; to search each pair's depths over
    every candidate, call :func:`search_depths` at it."""
    if not angles:
        raise ValueError("search_angles needs at least one (pitch, yaw) pair")
    middle = _middle(angles)
    first = _search_each(
        sections,
        images,
        sampler,
        positions_mm=positions_mm,
        angles=[angles[middle]],
        spacing_mm=spacing_mm,
        descending=descending,
        loss=loss,
        settings=settings,
        search=search,
    ).searches[0]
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
    warm = first.kept.linear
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
        found = _fit(sections, images, sampler, plans, loss, False, None, held, "angle sweep")
        for (a, scale), fits in zip(kept, found, strict=True):
            choice = ordered_choice(fits.loss, fits.positions_mm, **order)
            total = ordered_cost(fits.loss, fits.positions_mm, choice, **order)
            tables[a][scale] = (total, fits, choice)

    size = round(float(first.scale), 4)
    steps = (size, *(round(s, 4) for s in _around(size, search.refine_step)))
    run([(a, s) for a in every for s in steps])
    for _ in range(search.extend):
        run([(a, round(s, 4)) for a in every for s in _outward(tables[a], (), search.refine_step)])
    searches = []
    for a in every:
        table = tables[a]
        sizes = sorted(table)
        kept_size = _least(table)
        searches.append(
            DepthSearch(
                scales=sizes,
                totals=[table[key][0] for key in sizes],
                fits=[table[key][1] for key in sizes],
                scale=kept_size,
                choice=table[kept_size][2],
            )
        )
    totals = [min(found.totals) for found in searches]
    return AngleSearch(list(angles), searches, totals, int(np.argmin(totals)), middle)


def _middle(angles: Sequence[tuple[Any, Any]]) -> int:
    """The index of the pair nearest the mean pitch and yaw of *angles*."""
    held = np.array([[float(np.mean(pitch)), float(np.mean(yaw))] for pitch, yaw in angles])
    return int(np.argmin(np.square(held - held.mean(axis=0)).sum(axis=1)))


def _search_each(
    sections: Sequence[Section],
    images: StackImages,
    sampler: AtlasSampler,
    *,
    positions_mm: Any,
    angles: Sequence[tuple[Any, Any]],
    spacing_mm: Any,
    descending: bool,
    loss: Loss,
    settings: SearchSettings,
    search: DepthSearchSettings,
) -> AngleSearch:
    """:func:`search_depths` at every pair of *angles*, as one batched search:
    each pass runs every angle's sizes in one queue of batches."""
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
    coarse: list[_Tried] = [{} for _ in angles]

    def run(
        table: list[_Tried], read: StackImages, wanted: list[tuple[int, float, Any, Any]]
    ) -> None:
        if not wanted:
            return
        plans = [
            _plan(n, device, positions_mm, angles[a][0], angles[a][1], scale, kept, start)
            for a, scale, kept, start in wanted
        ]
        found = _fit(
            sections,
            read,
            sampler,
            plans,
            loss,
            False,
            None,
            held,
            f"depth search, {len(plans)} size{'s' if len(plans) != 1 else ''}",
        )
        for (a, scale, _, _), fits in zip(wanted, found, strict=True):
            choice = ordered_choice(fits.loss, fits.positions_mm, **order)
            total = ordered_cost(fits.loss, fits.positions_mm, choice, **order)
            table[a][scale] = (total, fits, choice)

    def fresh(table: list[_Tried], a: int, scales: Sequence[float]) -> list[float]:
        low, high = search.scale_limits
        keys: list[float] = []
        for scale in scales:
            key = round(float(scale), 4)
            if low <= key <= high and key not in table[a] and key not in keys:
                keys.append(key)
        return keys

    def coarse_sizes(scales: Callable[[int], Sequence[float]]) -> None:
        run(
            coarse,
            first,
            [
                (a, key, None, None)
                for a in range(len(angles))
                for key in fresh(coarse, a, scales(a))
            ],
        )

    grid = sorted(round(float(value), 4) for value in search.scales)
    coarse_sizes(lambda a: grid)
    for _ in range(search.extend):
        coarse_sizes(lambda a: _outward(coarse[a], grid, search.refine_step))
    coarse_sizes(lambda a: _around(_least(coarse[a]), search.refine_step))
    if not two_pass:
        return _angle_search(angles, coarse, [{} for _ in angles])
    fine: list[_Tried] = [{} for _ in angles]

    def fine_sizes(scales: Callable[[int], Sequence[float]]) -> None:
        wanted = {a: fresh(fine, a, scales(a)) for a in range(len(angles))}
        run(
            coarse,
            first,
            [
                (a, key, None, None)
                for a, keys in wanted.items()
                for key in keys
                if key not in coarse[a]
            ],
        )
        run(
            fine,
            images,
            [
                (a, key, _near_path(coarse[a][key], order, search), coarse[a][key][1].linear)
                for a, keys in wanted.items()
                for key in keys
            ],
        )

    fine_sizes(lambda a: (_least(coarse[a]), *_around(_least(coarse[a]), search.refine_step)))
    for _ in range(search.extend):
        fine_sizes(lambda a: _outward(fine[a], (), search.refine_step))
    return _angle_search(angles, fine, coarse)


def _least(table: _Tried) -> float:
    """The size whose ordered total is least."""
    return min(table, key=lambda key: table[key][0])


def _around(scale: float, step: float) -> tuple[float, float]:
    """The sizes *step* either side of *scale*."""
    return (scale - step, scale + step)


def _outward(table: _Tried, grid: Sequence[float], step: float) -> list[float]:
    """The next size past the first or last of *table*'s sizes when the best
    is there: one grid step of *grid* (or *step*) further that way."""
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
    """``(n, D)``: the candidates a coarse fit leaves for the fine one: within
    ``window_mm`` of its ordered path, or with an ordered slack under
    ``slack`` per section (at least ``slack_floor``), the ``most_kept`` of
    least slack per section."""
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


def _angle_search(
    angles: Sequence[tuple[Any, Any]], final: list[_Tried], coarse: list[_Tried]
) -> AngleSearch:
    """Each angle's :class:`DepthSearch` from its *final* pass (and its
    *coarse* one, when there were two)."""
    searches = []
    for table, first in zip(final, coarse, strict=True):
        sizes = sorted(table)
        kept = _least(table)
        searches.append(
            DepthSearch(
                scales=sizes,
                totals=[table[key][0] for key in sizes],
                fits=[table[key][1] for key in sizes],
                scale=kept,
                choice=table[kept][2],
                coarse_scales=sorted(first),
                coarse_totals=[first[key][0] for key in sorted(first)],
            )
        )
    totals = [min(found.totals) for found in searches]
    return AngleSearch(
        angles=list(angles),
        searches=searches,
        totals=totals,
        best=int(np.argmin(totals)),
    )
