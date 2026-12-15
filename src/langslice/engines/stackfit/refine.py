"""The stack's angles, size and depths refined together: :func:`refine_stack`.

:func:`~langslice.engines.stackfit.search.search_angles` compares a grid of
cutting angles, each one its own fit of every section; on the default loss
the totals of neighbouring angles differ by less than the fits' own noise, so
a grid tells angles apart poorly. :func:`refine_stack` starts from one
placement (the job's, a search's or an earlier refinement's) and moves every
section's position, the stack's pitch and yaw, the stack's size and every
section's in-plane map together, in one gradient descent over the whole
stack: every section's gradient pulls on the same two angles, so the stack's
anatomy decides them rather than one section's noise, and nothing is
quantized to a grid step.

A descent finds the well nearest where it starts. Several starting angles
(*seeds_deg*, offsets from the start's) run side by side in the same descent;
seeds that end at the same angles say the answer does not hang on the start,
and seeds that end apart at close totals are a tie to settle by looking.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.stackfit.geometry import PlaneFrame, plane_to_um
from langslice.engines.stackfit.images import StackImages
from langslice.engines.stackfit.search import (
    PROBE,
    PROBE_HINT,
    SEARCH,
    AngleSearch,
    DepthSearch,
    Loss,
    PairImages,
    SearchSettings,
    _cosine,
    _move,
    _Teller,
    default_loss,
)
from langslice.library.activity import reported
from langslice.library.proposal import Proposal
from langslice.library.sampler import AtlasSampler
from langslice.library.section import Section
from langslice.runtime.slots import GIB_PER_GPU_FIT, gpu_turn


@dataclass(frozen=True)
class RefineSettings:
    """The descent of :func:`refine_stack`, every part a script may change
    (``refine_stack(..., refine=replace(REFINE, iterations=400))``).

    *iterations* Adam steps (Adam's *adam_eps*), each part at its own rate,
    every rate falling on a cosine to *final_rate_share* of itself by the
    last step; the descent answers its best step per seed, not its last.
    The rates are the size of one step: *rate_angle_deg* for pitch and yaw,
    *rate_depth_mm* for each section's position, *rate_size* for the stack's
    log size, *rate_spacing* for the log of the stack's spacing when it is
    free, *rate_shape* for each section's rotation (radians), log size off
    the stack's, stretch and shear, and *rate_shift_px* (fit pixels) for its
    shift.

    The total a seed is judged by is the depth search's: each section's loss
    plus *keep_shape* times its squared rotation, stretch and shear from
    where it started (a section does not twist onto a plane it does not
    belong to), *keep_size* times the square of its log size off the
    stack's (sections of one brain shrank or swelled together), and
    *spacing_weight* times the squared relative error of each step between
    neighbours from the spacing (:func:`~.search.ordered_cost`). A batch
    of pairs takes as many as fit in one GPU fit's share of memory at
    *bytes_per_pair_pixel*; the descent runs over the whole stack, so a
    stack larger than that runs in several batches per step. With a tissue
    mask given, a section whose mask covers less than *least_tissue_share*
    of its image is refused: its
    outline term grows without bound and would pull the whole stack's angles
    and size. After every step each section is put at least
    *least_step_share* of its wanted step past the one before it, so the
    cutting order holds.

    After the descent, each angle that moves is probed *probe_deg* either
    side of the best seed's, the angles held there and everything else
    refined again for *probe_iterations* steps, beside the best seed's own
    angles refined the same way (0 turns the probe off): how much the total
    rises there (:attr:`StackRefinement.angle_rise`) says how sharply the
    loss decides each angle. On the default loss yaw rose by 0.1 to 0.5
    two degrees off on rodent coronal stacks and pitch by 0.01 or less on
    some of them: a flat angle is one to judge by eye."""

    iterations: int = 200
    rate_angle_deg: float = 0.25
    rate_depth_mm: float = 0.02
    rate_size: float = 0.005
    rate_spacing: float = 0.005
    rate_shape: float = 0.01
    rate_shift_px: float = 0.5
    final_rate_share: float = 0.05
    adam_eps: float = 1e-4
    keep_shape: float = 3.0
    keep_size: float = 10.0
    spacing_weight: float = 0.3
    bytes_per_pair_pixel: int = 130
    least_tissue_share: float = 0.01
    least_step_share: float = 0.25
    probe_deg: float = 2.0
    probe_iterations: int = 100


REFINE = RefineSettings()

HOLDABLE = frozenset({"pitch", "yaw", "depths", "spacing", "size", "in_plane"})


@dataclass
class StackRefinement:
    """What :func:`refine_stack` found, for ``b`` seeds and ``n`` sections.

    Attributes
    ----------
    sections
        The sections, in cutting order.
    seeds_deg
        ``(b, 2)``: the ``(pitch, yaw)`` each seed started from.
    angles_deg
        ``(b, 2)``: the ``(pitch, yaw)`` each seed ended at.
    positions_mm
        ``(b, n)``: each section's position.
    scale
        ``(b,)``: the stack's size over its physical size.
    spacing_mm
        ``(b,)``: the stack's mean step between neighbours.
    linear
        ``(b, n, 2, 3)``: each section's map from fit-grid pixels to native
        atlas pixels at its plane.
    loss
        ``(b, n)``: each section's loss, its priors in.
    totals, start_totals
        ``(b,)``: each seed's total at its best step and at its start
        (:class:`RefineSettings`); lower is better.
    best
        The seed of the least total.
    angle_rise
        ``(2, 2)``: how much the total rises with the pitch (first row) and
        the yaw (second row) held ``probe_deg`` below and above the best
        seed's and the rest refined again (:class:`RefineSettings`); NaN for
        an angle held or not probed. Near 0 the loss barely tells that angle
        apart; below 0 the probe found a lower total there.
    digests
        Each section as its images were read; the proposals carry them.
    """

    sections: list[Section]
    seeds_deg: np.ndarray
    angles_deg: np.ndarray
    positions_mm: np.ndarray
    scale: np.ndarray
    spacing_mm: np.ndarray
    linear: np.ndarray
    loss: np.ndarray
    totals: np.ndarray
    start_totals: np.ndarray
    best: int
    angle_rise: np.ndarray = field(default_factory=lambda: np.full((2, 2), np.nan))
    digests: dict[str, str] = field(default_factory=dict[str, str])

    @property
    def angles(self) -> tuple[float, float]:
        """The best seed's ``(pitch, yaw)``, for ``job.write(..., angles=)``."""
        pitch, yaw = (float(v) for v in self.angles_deg[self.best])
        return pitch, yaw

    def proposals(self, seed: int | None = None, *, note: str = "") -> list[Proposal]:
        """Two proposals per section, its position then its in-plane
        transform held at its plane, from *seed* (default :attr:`best`):
        ``job.write(found.proposals(), angles=found.angles)``, with the
        angles of the same seed."""
        k = self.best if seed is None else int(seed)
        angles = (float(self.angles_deg[k, 0]), float(self.angles_deg[k, 1]))
        label = note or "stack refinement"
        made: list[Proposal] = []
        for i, section in enumerate(self.sections):
            position = float(self.positions_mm[k, i])
            digest = self.digests.get(section.id)
            made.append(section.placed_at(position, digest=digest))
            made.append(
                section.transform_from(
                    self.linear[k, i],
                    note=label,
                    position_mm=position,
                    angles=angles,
                    digest=digest,
                )
            )
        return made


Start = DepthSearch | AngleSearch | StackRefinement | None


@dataclass(frozen=True)
class _StartBatch:
    """Where a refinement starts, as the optimizer holds it: ``(n,)``
    positions, the ``(pitch, yaw)`` and ``(n, 2, 3)`` fit-grid to
    native-pixel maps (each section's placement on its fit grid,
    ``Section.fit_to_native``; ``Section.transform_from`` takes it back)."""

    positions_mm: np.ndarray
    angles_deg: np.ndarray
    linear: np.ndarray


@reported("stackfit.refine_stack", "refine")
def refine_stack(
    sections: Sequence[Section],
    images: StackImages,
    sampler: AtlasSampler,
    *,
    start: Start = None,
    positions_mm: Any = None,
    angles: Sequence[float] | None = None,
    linear: Any = None,
    spacing_mm: Any = None,
    descending: bool = False,
    seeds_deg: Sequence[Sequence[float]] = ((0.0, 0.0),),
    hold: Collection[str] = (),
    loss: Loss = default_loss,
    shear: bool = False,
    settings: SearchSettings = SEARCH,
    refine: RefineSettings = REFINE,
) -> StackRefinement:
    """Refine the stack's pitch and yaw, its size, every section's position
    and every section's in-plane map together, nothing written (module text).

    Parameters
    ----------
    sections, images, sampler
        As :func:`~.search.search_depths` takes them: the sections in
        cutting order (rising positions, falling with *descending*) and
        their images in the same order.
    start
        Where to start: a :class:`~.search.DepthSearch` (its kept size's
        choice), an :class:`~.search.AngleSearch` (its best pair's), an
        earlier :class:`StackRefinement` (its best seed), or None for the
        job's own placement of the sections.
    positions_mm, angles
        ``(n,)`` positions and one ``(pitch, yaw)`` that replace the start's.
    linear
        ``(n, 2, 3)`` in-plane maps (fit-grid pixels to native atlas pixels)
        that replace the start's: the ``linear`` a search or an earlier
        refinement found, kept in a file by another script. A refinement
        moves each map a little from where it starts and does not find one:
        from the job's own placement, a section with no in-plane transform
        yet is refused (``PRECONDITION``) unless its map is given here. On a
        Kondo rat brain a descent started at a search's depths and angles
        with the unplaced job's maps ended 5 degrees of pitch from the
        curators' with the front sections a millimetre off; from the
        search's own maps it ended within two degrees, the depths where they were.
    spacing_mm
        The expected step between neighbours, one number or one per step
        (``(n - 1,)``, for gaps); None lets the stack's spacing move, with
        every step held near it.
    seeds_deg
        ``(pitch, yaw)`` offsets from the start's angles, each a seed of its
        own in the same descent: ``((0, 0),)`` refines the start; a cross
        such as ``((0, 0), (-6, 0), (6, 0), (0, -6), (0, 6))`` tells whether
        the answer hangs on the starting angles.
    hold
        What does not move: any of ``"pitch"``, ``"yaw"``, ``"depths"``,
        ``"spacing"``, ``"size"``, ``"in_plane"``.
    loss
        ``loss(sample, pair_images) -> (m,)``, as :func:`~.search.fit_at_planes`
        takes it.
    shear
        Also fit a shear per section.
    settings
        What the loss reads (``template_weight``,
        :class:`~.search.SearchSettings`).
    refine
        The descent and its priors (:class:`RefineSettings`).
    """
    if not sections:
        raise ValueError("refine_stack needs at least one section")
    unknown = set(hold) - HOLDABLE
    if unknown:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"hold takes {', '.join(sorted(HOLDABLE))}; not {', '.join(sorted(unknown))}",
        )
    if list(images.ids) != [section.id for section in sections]:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "images were read from other sections, or in another order, than sections",
        )
    placed = _start_batch(sections, start, positions_mm, angles, linear)
    seeds = np.asarray(seeds_deg, dtype=np.float64).reshape(-1, 2)
    if not len(seeds):
        raise ValueError("refine_stack needs at least one seed")
    descent = _Descent.build(
        sections,
        images,
        sampler,
        placed,
        seeds,
        spacing_mm,
        descending,
        set(hold),
        shear,
        settings,
        refine,
    )
    with gpu_turn(sampler.device):
        found = descent.run(loss)
        moving = [axis for axis, name in enumerate(("pitch", "yaw")) if name not in hold]
        if refine.probe_deg > 0 and moving:
            found.angle_rise = _angle_rise(
                found,
                images,
                sampler,
                moving,
                spacing_mm,
                descending,
                set(hold),
                shear,
                loss,
                settings,
                refine,
            )
    return found


def _angle_rise(
    found: StackRefinement,
    images: StackImages,
    sampler: AtlasSampler,
    moving: list[int],
    spacing_mm: Any,
    descending: bool,
    hold: set[str],
    shear: bool,
    loss: Loss,
    settings: SearchSettings,
    refine: RefineSettings,
) -> np.ndarray:
    """:attr:`StackRefinement.angle_rise` of *found*, the angles *moving*
    (0 pitch, 1 yaw) probed."""
    step = refine.probe_deg
    offsets = [(0.0, 0.0)]
    for axis in moving:
        for sign in (-1.0, 1.0):
            offset = [0.0, 0.0]
            offset[axis] = sign * step
            offsets.append((offset[0], offset[1]))
    probe = _Descent.build(
        found.sections,
        images,
        sampler,
        _start_batch(found.sections, found, None, None),
        np.asarray(offsets, dtype=np.float64),
        spacing_mm,
        descending,
        hold | {"pitch", "yaw"},
        shear,
        settings,
        replace(refine, iterations=refine.probe_iterations),
    )
    probed = probe.run(loss).totals
    rise = np.full((2, 2), np.nan)
    for k, axis in enumerate(moving):
        rise[axis] = probed[1 + 2 * k : 3 + 2 * k] - probed[0]
    return rise


def _start_batch(
    sections: Sequence[Section],
    start: Start,
    positions_mm: Any,
    angles: Sequence[float] | None,
    linear: Any = None,
) -> _StartBatch:
    """Where *start* (as :func:`refine_stack` takes it) puts *sections*,
    with *positions_mm*, *angles* and *linear* in place of its own when
    given."""
    n = len(sections)
    ids = [section.id for section in sections]
    if isinstance(start, AngleSearch):
        start = start.kept
    if isinstance(start, DepthSearch):
        fits = start.kept
        if [section.id for section in fits.sections] != ids:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "the search was of other sections")
        rows = np.arange(n)
        held = _StartBatch(
            fits.positions_mm[rows, start.choice].astype(np.float64),
            np.array(
                [
                    float(np.mean(fits.pitch_deg[rows, start.choice])),
                    float(np.mean(fits.yaw_deg[rows, start.choice])),
                ]
            ),
            fits.linear[rows, start.choice].astype(np.float64),
        )
    elif isinstance(start, StackRefinement):
        if [section.id for section in start.sections] != ids:
            raise RefusedError(RefusalCode.BAD_ARGUMENT, "the refinement was of other sections")
        held = _StartBatch(
            start.positions_mm[start.best].astype(np.float64),
            start.angles_deg[start.best].astype(np.float64),
            start.linear[start.best].astype(np.float64),
        )
    else:
        unplaced = [section.id for section in sections if section.position_mm is None]
        if unplaced and positions_mm is None:
            raise RefusedError(
                RefusalCode.PRECONDITION,
                f"{', '.join(unplaced[:5])} have no position: write positions first, "
                "pass positions_mm, or start from a search",
            )
        bare = [section.id for section in sections if section.affine is None]
        if bare and linear is None:
            raise RefusedError(
                RefusalCode.PRECONDITION,
                f"{', '.join(bare[:5])} have no in-plane transform: a refinement moves each "
                "section's map a little and does not find one. Start from a search (start=), "
                "give the maps it found (linear=), or write the transforms first",
            )
        held = _StartBatch(
            np.array([float(section.position_mm or 0.0) for section in sections]),
            np.asarray(np.mean([section.angles for section in sections], axis=0), np.float64),
            np.stack([section.fit_to_native for section in sections]).astype(np.float64),
        )
    if positions_mm is not None:
        given = np.asarray(positions_mm, dtype=np.float64).reshape(-1)
        if given.shape != (n,):
            raise RefusedError(RefusalCode.BAD_ARGUMENT, f"positions_mm takes {n} numbers")
        held = _StartBatch(given, held.angles_deg, held.linear)
    if linear is not None:
        maps = np.asarray(linear, dtype=np.float64)
        if maps.shape != (n, 2, 3):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, f"linear takes {n} maps of 2 rows and 3 columns"
            )
        held = _StartBatch(held.positions_mm, held.angles_deg, maps)
    if angles is not None:
        held = _StartBatch(
            held.positions_mm, np.asarray(angles, dtype=np.float64).reshape(2), held.linear
        )
    return held


@dataclass
class _Descent:
    """One refinement's tensors and parameters: ``b`` seeds of ``n``
    sections, ``m = b * n`` pairs, pair ``j`` section ``j % n`` of seed
    ``j // n``."""

    sections: list[Section]
    frame: PlaneFrame
    sampler: AtlasSampler
    batches: list[torch.Tensor]
    pair_images: list[PairImages]
    fit_xy: torch.Tensor
    held: torch.Tensor
    held_log_size: torch.Tensor
    centre: torch.Tensor
    params: dict[str, torch.Tensor]
    spacing: torch.Tensor | None
    sign: float
    seeds: np.ndarray
    hold: set[str]
    refine: RefineSettings
    um_per_px: float
    digests: dict[str, str]

    @classmethod
    def build(
        cls,
        sections: Sequence[Section],
        images: StackImages,
        sampler: AtlasSampler,
        placed: _StartBatch,
        seeds: np.ndarray,
        spacing_mm: Any,
        descending: bool,
        hold: set[str],
        shear: bool,
        settings: SearchSettings,
        refine: RefineSettings,
    ) -> _Descent:
        """The descent from *placed*, one seed per row of *seeds*."""
        device = sampler.device
        n, b = len(sections), len(seeds)
        stain = images.stain.to(device)
        tissue = images.tissue.to(device)
        background = images.background.to(device)
        valid = images.valid.to(device)
        fit_xy = images.fit_xy.to(device)
        share = (tissue.sum(dim=(1, 2, 3)) / valid.sum(dim=(1, 2, 3)).clamp_min(1.0)).cpu()
        bare = [
            s.id
            for s, v in zip(sections, share.tolist(), strict=True)
            if images.masked and v < refine.least_tissue_share
        ]
        if bare:
            raise RefusedError(
                RefusalCode.PRECONDITION,
                f"{', '.join(bare)}: the tissue mask given covers almost nothing; give those "
                "sections another mask (StackImages.read(tissue=)), or leave them out",
            )
        weight = tissue if images.masked else tissue * stain
        centre = (weight[:, 0, ..., None] * fit_xy).sum(dim=(1, 2)) / weight.sum(dim=(1, 2, 3))[
            :, None
        ].clamp_min(1e-6)
        physical = np.array(
            [
                section.fit_um_per_px / float(np.sqrt(np.prod(section.plane.px_um)))
                for section in sections
            ]
        )
        held_size = np.sqrt(np.abs(np.linalg.det(placed.linear[:, :, :2])))
        held_log = np.log(held_size / physical)
        size_start = float(np.median(held_log))
        sign = -1.0 if descending else 1.0
        positions = np.repeat(placed.positions_mm[None], b, axis=0)
        angles = placed.angles_deg[None] + seeds

        def parameter(values: Any, name: str) -> torch.Tensor:
            moving = name not in hold
            return torch.as_tensor(
                np.asarray(values, dtype=np.float32), device=device
            ).requires_grad_(moving)

        moving_shape = "in_plane" not in hold
        params = {
            "angles": torch.as_tensor(angles, dtype=torch.float32, device=device).requires_grad_(
                not {"pitch", "yaw"} <= hold
            ),
            "positions": parameter(positions, "depths"),
            "size": parameter(np.full(b, size_start), "size"),
            "residual": torch.as_tensor(
                np.repeat((held_log - size_start)[None], b, axis=0),
                dtype=torch.float32,
                device=device,
            ).requires_grad_(moving_shape),
            "turn": torch.zeros((b, n), device=device, requires_grad=moving_shape),
            "stretch": torch.zeros((b, n), device=device, requires_grad=moving_shape),
            "skew": torch.zeros((b, n), device=device, requires_grad=moving_shape and shear),
            "shift": torch.zeros((b, n, 2), device=device, requires_grad=moving_shape),
        }
        spacing = _spacing(spacing_mm, placed.positions_mm, sign, n, device)
        if spacing_mm is None and n > 1:
            params["log_spacing"] = (
                torch.log(spacing).repeat(b).requires_grad_("spacing" not in hold)
            )
            spacing = None
        pixels = int(images.stain.shape[-1]) * int(images.stain.shape[-2])
        per_batch = max(
            1, int(GIB_PER_GPU_FIT * 2**30 // max(1, pixels * refine.bytes_per_pair_pixel))
        )
        pairs = torch.arange(b * n, device=device)
        batches = list(torch.split(pairs, per_batch))
        pair_images = []
        for batch in batches:
            rows = batch % n
            pair_images.append(
                PairImages(
                    stain=stain[rows],
                    tissue=tissue[rows],
                    background=background[rows],
                    valid=valid[rows],
                    masked=images.masked,
                    settings=settings,
                )
            )
        return cls(
            sections=list(sections),
            frame=PlaneFrame.of(sections[0].plane.atlas, sections[0].plane.plane),
            sampler=sampler,
            batches=batches,
            pair_images=pair_images,
            fit_xy=fit_xy,
            held=torch.as_tensor(placed.linear, dtype=torch.float32, device=device),
            held_log_size=torch.as_tensor(held_log, dtype=torch.float32, device=device),
            centre=centre,
            params=params,
            spacing=spacing,
            sign=sign,
            seeds=seeds,
            hold=hold,
            refine=refine,
            um_per_px=images.um_per_px,
            digests=dict(images.digests),
        )

    @property
    def n(self) -> int:
        return len(self.sections)

    def _batch(
        self, pairs: torch.Tensor, images: PairImages, loss: Loss
    ) -> tuple[torch.Tensor, ...]:
        """``(k,)`` loss and prior terms of the pairs *pairs*, and their
        ``(k, 2, 2)`` moves."""
        p = self.params
        n = self.n
        seed, row = pairs // n, pairs % n
        position = p["positions"].reshape(-1)[pairs]
        pitch, yaw = p["angles"][seed, 0], p["angles"][seed, 1]
        to_um = plane_to_um(self.frame, position, pitch, yaw)
        held = self.held[row]
        matrix, offset = held[:, :, :2], held[:, :, 2]
        to_grid = self.sampler.to_grid
        plane_grid = to_grid[:, :3] @ to_um
        fit_grid = plane_grid[:, :, :2] @ matrix
        grid_offset = (plane_grid[:, :, :2] @ offset[..., None])[..., 0] + plane_grid[:, :, 2]
        grid_offset = grid_offset + to_grid[:, 3]
        residual = p["residual"].reshape(-1)[pairs]
        log_scale = p["size"][seed] + residual - self.held_log_size[row]
        turn = p["turn"].reshape(-1)[pairs]
        stretch = p["stretch"].reshape(-1)[pairs]
        skew = p["skew"].reshape(-1)[pairs]
        shift = p["shift"].reshape(-1, 2)[pairs]
        move = _move(turn, log_scale, stretch, skew)
        centre = self.centre[row]
        pixel = fit_grid @ move
        moved = (fit_grid @ (centre + shift)[..., None])[..., 0] + grid_offset
        relative = self.fit_xy[row] - centre[:, None, None, :]
        grid = torch.addcmul(
            torch.addcmul(moved[:, None, None, :], relative[..., :1], pixel[:, None, None, :, 0]),
            relative[..., 1:],
            pixel[:, None, None, :, 1],
        )
        value = loss(self.sampler.at_grid(grid), images)
        if value.shape != (int(pairs.shape[0]),):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"the loss gave a value of shape {tuple(value.shape)} for {int(pairs.shape[0])} "
                "pairs; it gives one value per pair",
            )
        bent = turn.square() + stretch.square() + skew.square()
        keep = self.refine.keep_shape * bent + self.refine.keep_size * residual.square()
        return value + keep, move, shift, centre, held

    def _wanted_steps(self) -> torch.Tensor:
        """``(b, n - 1)``: the step each pair of neighbours is held near."""
        positions = self.params["positions"]
        if self.spacing is None:
            wanted = torch.exp(self.params["log_spacing"])[:, None]
        else:
            wanted = self.spacing[None, :]
        return wanted.expand(positions.shape[0], self.n - 1)

    def keep_order(self) -> None:
        """Put each section at least ``least_step_share`` of its wanted step
        past the one before it, in cutting order: a spacing prior alone lets
        two sections that both fit one plane meet or pass each other."""
        positions = self.params["positions"]
        if self.n < 2 or not positions.requires_grad:
            return
        with torch.no_grad():
            least = self.refine.least_step_share * self._wanted_steps()
            for i in range(1, self.n):
                floor = positions[:, i - 1] + self.sign * least[:, i - 1]
                held = positions[:, i]
                positions[:, i] = (
                    torch.maximum(held, floor) if self.sign > 0 else torch.minimum(held, floor)
                )

    def _spacing_cost(self) -> torch.Tensor:
        """``(b,)``: the spacing prior of each seed's positions."""
        positions = self.params["positions"]
        if self.n < 2:
            return torch.zeros(positions.shape[0], device=positions.device)
        step = self.sign * (positions[:, 1:] - positions[:, :-1])
        wanted = self._wanted_steps()
        return self.refine.spacing_weight * ((step - wanted) / wanted).square().sum(dim=1)

    def _evaluate(self, loss: Loss, backward: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """``(b, n)`` per-section values and ``(b,)`` totals at the
        parameters as they are, the gradients summed into them with
        *backward*."""
        b = len(self.seeds)
        values = torch.empty(b * self.n, device=self.centre.device)
        for pairs, images in zip(self.batches, self.pair_images, strict=True):
            value = self._batch(pairs, images, loss)[0]
            if backward:
                if value.requires_grad:
                    value.sum().backward()
            values[pairs] = value.detach()
        spacing = self._spacing_cost()
        if backward and spacing.requires_grad:
            spacing.sum().backward()
        per_section = values.reshape(b, self.n)
        return per_section, per_section.sum(dim=1) + spacing.detach()

    def check(self, loss: Loss) -> None:
        """``RefusedError`` ``BAD_ARGUMENT`` when *loss* does not give each pair a
        value of its own: the first pair's value alone and among its batch
        differ (``PROBE``)."""
        pairs, images = self.batches[0], self.pair_images[0]
        if int(pairs.shape[0]) < 2:
            return
        alone = PairImages(
            stain=images.stain[:1],
            tissue=images.tissue[:1],
            background=images.background[:1],
            valid=images.valid[:1],
            masked=images.masked,
            settings=images.settings,
        )
        with torch.no_grad():
            together = float(self._batch(pairs, images, loss)[0][0])
            single = float(self._batch(pairs[:1], alone, loss)[0][0])
        if not np.isclose(together, single, rtol=PROBE.rtol, atol=PROBE.atol):
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"the loss of a pair changes with the other pairs of its batch ({single:.6g} "
                f"alone, {together:.6g} among {int(pairs.shape[0])}): each pair's value comes "
                f"from its own images and sample only{PROBE_HINT}",
            )

    def run(self, loss: Loss) -> StackRefinement:
        """The descent, its best step per seed kept."""
        self.check(loss)
        refine = self.refine
        p = self.params
        rates = {
            "angles": refine.rate_angle_deg,
            "positions": refine.rate_depth_mm,
            "size": refine.rate_size,
            "log_spacing": refine.rate_spacing,
            "residual": refine.rate_shape,
            "turn": refine.rate_shape,
            "stretch": refine.rate_shape,
            "skew": refine.rate_shape,
            "shift": refine.rate_shift_px,
        }
        moving = {name: value for name, value in p.items() if value.requires_grad}
        held_angles = torch.tensor(
            [name not in self.hold for name in ("pitch", "yaw")],
            dtype=torch.float32,
            device=self.centre.device,
        )
        best_parts = {name: value.detach().clone() for name, value in p.items()}
        b = len(self.seeds)
        best = torch.full((b,), float("inf"), device=self.centre.device)
        start_totals = None
        steps = refine.iterations if moving else 0
        teller = _Teller.start("stack refinement", b * self.n, self.n, self.um_per_px, 1, steps)

        def keep_best(totals: torch.Tensor) -> None:
            better = totals < best
            best.copy_(torch.where(better, totals, best))
            for name, value in p.items():
                chosen = better.reshape(-1, *([1] * (value.dim() - 1)))
                best_parts[name].copy_(torch.where(chosen, value.detach(), best_parts[name]))

        groups = [{"params": [value], "lr": rates[name]} for name, value in moving.items()]
        optimizer = torch.optim.Adam(groups or [torch.zeros(1)], eps=refine.adam_eps)
        for k in range(steps):
            teller.step(k)
            share = _cosine(k, refine.iterations, refine.final_rate_share)
            for group, name in zip(optimizer.param_groups, moving, strict=True):
                group["lr"] = rates[name] * share
            optimizer.zero_grad(set_to_none=True)
            _, totals = self._evaluate(loss, backward=True)
            if start_totals is None:
                start_totals = totals.clone()
            keep_best(totals)
            angles_grad = p["angles"].grad
            if angles_grad is not None:
                angles_grad.mul_(held_angles)
            optimizer.step()
            self.keep_order()
        teller.batch_done()
        teller.end()
        with torch.no_grad():
            totals = self._evaluate(loss, backward=False)[1]
            if start_totals is None:
                start_totals = totals.clone()
            keep_best(totals)
            for name, value in p.items():
                value.copy_(best_parts[name])
            return self._result(loss, start_totals)

    def _result(self, loss: Loss, start_totals: torch.Tensor) -> StackRefinement:
        """The parameters as they stand, as a :class:`StackRefinement`."""
        b, n = len(self.seeds), self.n
        device = self.centre.device
        per_section, totals = self._evaluate(loss, backward=False)
        linear = torch.empty((b * n, 2, 3), device=device)
        bottom = torch.tensor([0.0, 0.0, 1.0], device=device)
        for pairs, images in zip(self.batches, self.pair_images, strict=True):
            _, move, shift, centre, held = self._batch(pairs, images, loss)
            in_fit = torch.cat(
                [move, (centre + shift - (move @ centre[..., None])[..., 0])[..., None]], -1
            )
            square = torch.cat([in_fit, bottom.expand(int(pairs.shape[0]), 1, 3)], dim=1)
            linear[pairs] = held @ square
        p = self.params
        positions = p["positions"].detach().cpu().numpy().astype(np.float64)
        if "log_spacing" in p:
            spacing = np.exp(p["log_spacing"].detach().cpu().numpy().astype(np.float64))
        else:
            steps = self.sign * np.diff(positions, axis=1)
            spacing = steps.mean(axis=1) if n > 1 else np.zeros(b)
        totals_np = totals.cpu().numpy().astype(np.float64)
        return StackRefinement(
            sections=list(self.sections),
            seeds_deg=self.seeds.copy(),
            angles_deg=p["angles"].detach().cpu().numpy().astype(np.float64),
            positions_mm=positions,
            scale=np.exp(p["size"].detach().cpu().numpy().astype(np.float64)),
            spacing_mm=spacing,
            linear=linear.cpu().numpy().astype(np.float64).reshape(b, n, 2, 3),
            loss=per_section.cpu().numpy().astype(np.float64),
            totals=totals_np,
            start_totals=start_totals.detach().cpu().numpy().astype(np.float64),
            best=int(np.argmin(totals_np)),
            digests=self.digests,
        )


def _spacing(
    spacing_mm: Any, positions_mm: np.ndarray, sign: float, n: int, device: Any
) -> torch.Tensor:
    """The expected steps ``(n - 1,)`` as given, or, with *spacing_mm* None,
    the mean step of the start's positions (at least a micrometre)."""
    if spacing_mm is not None:
        steps = np.broadcast_to(np.asarray(spacing_mm, dtype=np.float64), (max(n - 1, 0),))
        return torch.as_tensor(steps.copy(), dtype=torch.float32, device=device)
    if n < 2:
        return torch.ones((), device=device)
    mean = abs(float(sign * (positions_mm[-1] - positions_mm[0]) / (n - 1)))
    return torch.tensor(max(mean, 1e-3), device=device)
