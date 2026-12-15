"""LDDMM's transform, the flow of time-varying velocity fields: :class:`VelocityField`.

LDDMM carries every point along a velocity field for a unit of time, in a
few steps, each step's field its own. A field that is smooth moves
neighbours together, so the transform the steps compose is one to one (a
diffeomorphism): it bends without folding or tearing where the same bend
made in one step, or a displacement field
(:class:`~langslice.engines.stackfit.warp.WarpField`), folds. A bend many
kernel widths large needs more steps: no single step may carry a point past
its neighbour.

The transform maps points of the fixed image (the section) to points of the
moving image (the atlas), as ITK's and ANTs's do: the atlas is sampled at
the transformed points.

The parameters are not the velocities but what a smoothing kernel turns
into them (``whitened_velocity``; ``velocity()`` is the kernel applied):
every value of the parameters is a smooth field, and a plain gradient step
on them is the smoothed gradient step LDDMM takes on the velocities, so any
torch optimizer fits it. The kernel is the inverse of
``(1 - kernel_um^2 * Laplacian)^power``, STalign's and emlddmm's
regularizer: ``kernel_um`` is the width below which the transform does not
bend. :meth:`VelocityField.regularization` is what the regularizer charges,
in square micrometres: a shift of ``d`` micrometres of everything costs
``d * d``, and a bend costs more the finer it is.

The same transform bends each section in its plane
(:meth:`VelocityField.per_section`: one field per section over the atlas
plane, read as :class:`WarpField` is) or the whole atlas in three dimensions
(:meth:`VelocityField.whole_stack`: one field over the volume, every
section's points carried through it, so neighbouring sections bend
together). The metric, its weights and the loop are the script's.

:meth:`VelocityField.transform` hands one fitted field on as a
:class:`VelocityTransform`, a :class:`~langslice.core.geometry.transforms.Transform`
like any other: ``initial @ field.transform(frame=...)`` is a registration's
result, and ``section.proposal_from`` takes it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.engines.stackfit.model import StackPlacement


@dataclass(frozen=True)
class _Flow:
    """The numbers of a velocity field left at their defaults.

    ``steps`` fields are flowed through one after another; ``power`` is the
    regularizer's (2, as STalign and emlddmm run it); the velocity grid's
    nodes stand ``spacing_kernels`` kernel widths apart (half a width, as
    STalign's) and reach ``margin_kernels`` widths past the box, because the
    kernel is applied in Fourier space, where one edge of the grid is the
    other's neighbour.
    """

    steps: int = 5
    power: float = 2.0
    spacing_kernels: float = 0.5
    margin_kernels: float = 2.0
    grid_tolerance: float = 1e-9
    inverse_sweeps: int = 30
    points_per_block: int = 1 << 18


FLOW = _Flow()


def flow(
    points_um: torch.Tensor,
    velocity_um: torch.Tensor,
    low_um: torch.Tensor,
    high_um: torch.Tensor,
) -> torch.Tensor:
    """``(fields, m, d)``: *points_um* ``(fields, m, d)`` carried through
    *velocity_um* ``(fields, steps, d, *grid)``, whose grid spans *low_um* to
    *high_um* ``(d,)`` with a node on each. The grid's axes run in the
    reverse order of a point's components (a 2-D field is ``(rows, cols)``
    for points ``(x, y)``).

    Each step moves a point against its field, the last field first: the map
    is ``(id - v[0] / steps)`` of ``(id - v[1] / steps)`` of ... , the
    position field STalign's ``v_to_phii`` integrates (the tests hold the
    two equal). A point off the grid moves as the nearest node does."""
    steps, dims = int(velocity_um.shape[1]), int(points_um.shape[-1])
    span = (high_um - low_um).clamp_min(1e-9)
    lead = (points_um.shape[0],) + (1,) * (dims - 1)
    held = points_um
    for step in reversed(range(steps)):
        unit = ((held - low_um) / span * 2.0 - 1.0).reshape(*lead, -1, dims)
        read = F.grid_sample(
            velocity_um[:, step], unit, mode="bilinear", padding_mode="border", align_corners=True
        )
        held = held - read.reshape(read.shape[0], dims, -1).transpose(1, 2) / steps
    return held


class VelocityField(torch.nn.Module):
    """Smooth velocity fields over a box, and the transform their flow makes.

    Parameters
    ----------
    low, high
        The box the points lie in, one number per axis (2 or 3 axes), in the
        points' units.
    kernel_um
        The kernel's width: the scale below which the transform does not bend.
    unit_um
        Micrometres per point unit, one for every axis or one per axis (the
        atlas's resolution for native pixels; 1 for atlas micrometres).
    fields
        How many transforms: one per section, or 1 for every point given.
    spacing_um
        The velocity grid's node spacing; None is half of *kernel_um*.
    steps
        The fields flowed through, one after another.
    power
        The regularizer's power.
    margin_um
        How far the grid reaches past the box; None is two kernel widths.
    device
        The torch device.
    dtype
        The torch dtype of the parameters (torch's default when None).

    Attributes
    ----------
    whitened_velocity
        ``(fields, steps, d, *grid)``, zero to start (the identity): the
        parameters to fit.
    """

    def __init__(
        self,
        low: Sequence[float],
        high: Sequence[float],
        *,
        kernel_um: float,
        unit_um: float | Sequence[float] = 1.0,
        fields: int = 1,
        spacing_um: float | None = None,
        steps: int = FLOW.steps,
        power: float = FLOW.power,
        margin_um: float | None = None,
        device: Any = "cpu",
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        dims = len(low)
        if dims not in (2, 3) or len(high) != dims:
            raise ValueError("a velocity field's box has 2 or 3 axes, low and high alike")
        if not kernel_um > 0 or steps < 1 or fields < 1:
            raise ValueError("kernel_um is above 0, and steps and fields are 1 or more")
        units = [float(unit_um)] * dims if isinstance(unit_um, (int, float)) else list(unit_um)
        if len(units) != dims:
            raise ValueError("unit_um is one number, or one per axis")
        margin = FLOW.margin_kernels * kernel_um if margin_um is None else float(margin_um)
        asked = FLOW.spacing_kernels * kernel_um if spacing_um is None else float(spacing_um)
        low_um = [float(a) * u - margin for a, u in zip(low, units, strict=True)]
        high_um = [float(b) * u + margin for b, u in zip(high, units, strict=True)]
        counts = [
            max(2, math.ceil((b - a) / asked - FLOW.grid_tolerance) + 1)
            for a, b in zip(low_um, high_um, strict=True)
        ]
        spacing = [(b - a) / (c - 1) for a, b, c in zip(low_um, high_um, counts, strict=True)]
        self.fields, self.steps, self.dims = int(fields), int(steps), dims
        self.kernel_um, self.power = float(kernel_um), float(power)
        self.spacing_um = tuple(spacing)
        grid = tuple(reversed(counts))
        held = torch.get_default_dtype() if dtype is None else dtype
        self.whitened_velocity = torch.nn.Parameter(
            torch.zeros((fields, steps, dims, *grid), device=device, dtype=held)
        )
        self.unit_um: torch.Tensor
        self.low_um: torch.Tensor
        self.high_um: torch.Tensor
        self.root_kernel: torch.Tensor
        self.register_buffer("unit_um", torch.tensor(units, device=device, dtype=held))
        self.register_buffer("low_um", torch.tensor(low_um, device=device, dtype=held))
        self.register_buffer("high_um", torch.tensor(high_um, device=device, dtype=held))
        self.register_buffer(
            "root_kernel",
            kernel_spectrum(grid, tuple(reversed(spacing)), kernel_um, power, device, held),
        )

    @classmethod
    def per_section(
        cls, placement: StackPlacement, *, kernel_um: float, **options: Any
    ) -> VelocityField:
        """One in-plane transform per section of *placement*, over the atlas
        plane's native pixels: ``field.native(placement.native(fit_xy))`` is
        each pixel's bent native position, as ``WarpField.native`` gives it,
        and ``warp_proposals`` proposes it. *options* are the class's."""
        frame = placement.frame
        along_x, along_y = (frame.row, frame.col) if frame.transposed else (frame.col, frame.row)
        return cls(
            (0.0, 0.0),
            (frame.shape[along_x] - 1.0, frame.shape[along_y] - 1.0),
            kernel_um=kernel_um,
            unit_um=(frame.resolution_um[along_x], frame.resolution_um[along_y]),
            fields=len(placement.sections),
            device=placement.matrix.device,
            **options,
        )

    @classmethod
    def whole_stack(
        cls, placement: StackPlacement, *, kernel_um: float, **options: Any
    ) -> VelocityField:
        """One 3-D transform of the atlas volume for the whole stack:
        ``field.transform_points(placement.points(fit_xy))`` is where each
        section pixel reads the atlas, in micrometres, on its plane or off it
        (``placement.in_plane`` gives the part on the plane and how far off
        the rest lies). *options* are the class's."""
        frame = placement.frame
        extent = [(n - 1.0) * r for n, r in zip(frame.shape, frame.resolution_um, strict=True)]
        return cls(
            (0.0, 0.0, 0.0),
            extent,
            kernel_um=kernel_um,
            device=placement.matrix.device,
            **options,
        )

    def velocity(self) -> torch.Tensor:
        """``(fields, steps, d, *grid)``: the velocity fields, micrometres
        per unit of time, the kernel applied to :attr:`whitened_velocity`."""
        axes = tuple(range(-self.dims, 0))
        size = tuple(self.whitened_velocity.shape[-self.dims :])
        spectrum = torch.fft.rfftn(self.whitened_velocity, dim=axes) * self.root_kernel
        return torch.fft.irfftn(spectrum, s=size, dim=axes)

    def transform_points(self, points: torch.Tensor, *, on_grid: bool = False) -> torch.Tensor:
        """*points* ``(fields, ..., d)`` of the fixed image carried to the
        moving image, in their own units and shape; with one field, points
        of any shape. *on_grid* reads the flow composed on the velocity
        grid (:func:`composed_on_grid`, emlddmm's) at the points rather than
        flowing each point."""
        shape = points.shape
        if self.fields > 1 and shape[0] != self.fields:
            raise ValueError(
                f"the transform holds {self.fields} fields; the points' first axis is one each"
            )
        flat = points.reshape(self.fields, -1, self.dims) * self.unit_um
        if on_grid:
            moved = composed_on_grid(self.velocity(), self.low_um, self.high_um)
            carried = _read(moved, flat, self.low_um, self.high_um)
        else:
            carried = flow(flat, self.velocity(), self.low_um, self.high_um) - flat
        return points + (carried / self.unit_um).reshape(shape)

    def native(self, linear_native: torch.Tensor) -> torch.Tensor:
        """``(n, H, W, 2)``: *linear_native* (``StackPlacement.native``) bent
        by a :meth:`per_section` transform."""
        return self.transform_points(linear_native)

    def regularization(self) -> torch.Tensor:
        """``(fields,)``: what the regularizer charges each transform,
        square micrometres (module text): the mean square of
        :attr:`whitened_velocity` over the steps and the grid."""
        squared = self.whitened_velocity.square().sum(dim=2)
        return squared.mean(dim=tuple(range(1, squared.dim())))

    def grid_transform(self, index: int = 0, *, frame: AffineTransform | None = None) -> Transform:
        """Transform *index* as :meth:`transform_points` reads it ``on_grid``:
        a :class:`~langslice.core.geometry.transforms.DisplacementField` on
        the velocity grid whose inverse is the reverse flow composed on the
        same grid, between *frame* and its inverse as :meth:`transform`."""
        with torch.no_grad():
            velocity = self.velocity()[index : index + 1]
            forward = composed_on_grid(velocity, self.low_um, self.high_um)[0]
            backward = composed_on_grid(velocity, self.low_um, self.high_um, inverse=True)[0]
        spacing = [float(v) for v in self.spacing_um]
        origin = [float(v) for v in self.low_um.detach().cpu()]

        def image(displacement: torch.Tensor) -> Image:
            held = displacement.detach().double().cpu().numpy()
            return Image.from_spacing(np.moveaxis(held, 0, -1), spacing, origin)

        unit = self.unit_um.detach().double().cpu().numpy()
        to_um = AffineTransform(np.diag([*unit, 1.0]))
        held = to_um if frame is None else to_um @ frame
        assert isinstance(held, AffineTransform)
        field = DisplacementField(image(forward), image(backward))
        return held.inverse() @ field @ held

    def transform(
        self, index: int = 0, *, frame: AffineTransform | None = None
    ) -> VelocityTransform:
        """Transform *index* (one of :attr:`fields`) as it stands, a
        :class:`VelocityTransform` of the field's own points
        (:meth:`transform_points`'), or of the points the affine *frame*
        takes to them and brings back."""
        unit = self.unit_um.detach().double().cpu().numpy()
        to_um = AffineTransform(np.diag([*unit, 1.0]))
        held = to_um if frame is None else to_um @ frame
        assert isinstance(held, AffineTransform)
        return VelocityTransform(
            self.velocity()[index].detach().double().cpu().numpy(),
            tuple(float(v) for v in self.low_um.detach().cpu()),
            tuple(float(v) for v in self.high_um.detach().cpu()),
            held,
        )


class VelocityTransform(Transform):
    """The transform a fitted velocity field makes, ITK's ``Transform``:
    fixed points to moving points.

    *velocity* is ``(steps, d, *grid)`` in micrometres per unit of time over
    the box *low_um* to *high_um* (a node on each corner, :func:`flow`'s
    layout); *frame* (an affine, fixed points to the field's micrometres)
    carries a point there, the flow moves it, and *frame*'s inverse brings
    it back: a transform of the fixed space, so a registration's result is
    ``initial @ transform``. :meth:`inverse` flows the other way, each step
    solved by fixed-point sweeps (the backward step ``x - v(x) / steps``
    undone exactly where the field is smooth)."""

    def __init__(
        self,
        velocity: npt.ArrayLike,
        low_um: tuple[float, ...],
        high_um: tuple[float, ...],
        frame: AffineTransform,
        *,
        inverted: bool = False,
    ) -> None:
        self.velocity = np.asarray(velocity, dtype=np.float64)
        dims = self.velocity.shape[1]
        if self.velocity.ndim != dims + 2 or len(low_um) != dims or len(high_um) != dims:
            raise ValueError("a velocity is (steps, d, *grid) over a box of d axes")
        if frame.matrix.shape != (dims + 1, dims + 1):
            raise ValueError(f"the frame is a {dims}-D affine")
        self.low_um, self.high_um = tuple(low_um), tuple(high_um)
        self.frame = frame
        self.inverted = inverted

    def transform_points(self, points: npt.ArrayLike) -> np.ndarray:
        held = np.asarray(points, dtype=np.float64)
        dims = self.velocity.shape[1]
        if held.shape[-1:] != (dims,):
            raise ValueError(f"the transform reads points (..., {dims}); got {held.shape}")
        flat = self.frame.transform_points(held.reshape(-1, dims))
        velocity = torch.from_numpy(self.velocity)[None]
        low = torch.tensor(self.low_um, dtype=torch.float64)
        high = torch.tensor(self.high_um, dtype=torch.float64)
        moved = np.empty_like(flat)
        with torch.no_grad():
            for first in range(0, len(flat), FLOW.points_per_block):
                block = torch.from_numpy(flat[first : first + FLOW.points_per_block])[None]
                carried = (
                    inverse_flow(block, velocity, low, high)
                    if self.inverted
                    else flow(block, velocity, low, high)
                )
                moved[first : first + FLOW.points_per_block] = carried[0].numpy()
        return self.frame.inverse().transform_points(moved).reshape(held.shape)

    def inverse(self) -> VelocityTransform:
        return VelocityTransform(
            self.velocity, self.low_um, self.high_um, self.frame, inverted=not self.inverted
        )


def _read(
    field: torch.Tensor, points: torch.Tensor, low: torch.Tensor, high: torch.Tensor
) -> torch.Tensor:
    """``(fields, m, d)``: *field* ``(fields, d, *grid)`` read linearly at
    *points* ``(fields, m, d)`` over the box *low* to *high*, the edge's
    value carried on past it."""
    dims = int(points.shape[-1])
    lead = (points.shape[0],) + (1,) * (dims - 1)
    unit = ((points - low) / (high - low).clamp_min(1e-9) * 2.0 - 1.0).reshape(*lead, -1, dims)
    read = F.grid_sample(field, unit, mode="bilinear", padding_mode="border", align_corners=True)
    return read.reshape(read.shape[0], dims, -1).transpose(1, 2)


def composed_on_grid(
    velocity_um: torch.Tensor,
    low_um: torch.Tensor,
    high_um: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """``(fields, d, *grid)``: the displacement of :func:`flow` at the
    velocity grid's nodes, the steps composed on the grid (emlddmm's
    ``v_to_phii``, the method of characteristics): each step moves the nodes
    against its field and reads the steps before at the moved nodes,
    linearly. Between nodes it differs from :func:`flow` by the linear
    reading. *inverse* composes the reverse flow (``x + v / steps``, the
    first field first): the inverse transform on the same grid."""
    steps, dims = int(velocity_um.shape[1]), int(velocity_um.shape[2])
    grid = velocity_um.shape[3:]
    axes = [
        torch.linspace(float(low_um[k]), float(high_um[k]), int(grid[dims - 1 - k]))
        for k in range(dims)
    ]
    mesh = torch.meshgrid(*reversed(axes), indexing="ij")
    nodes = torch.stack(list(reversed(mesh)), dim=-1).to(velocity_um)
    nodes = nodes.reshape(1, -1, dims).expand(velocity_um.shape[0], -1, -1)
    moved = torch.zeros_like(velocity_um[:, 0])
    order = reversed(range(steps)) if inverse else range(steps)
    sign = 1.0 if inverse else -1.0
    for step in order:
        shift = velocity_um[:, step].reshape(velocity_um.shape[0], dims, -1).transpose(1, 2)
        landed = nodes + sign * shift / steps
        read = _read(moved, landed, low_um, high_um) + landed - nodes
        moved = read.transpose(1, 2).reshape(moved.shape)
    return moved


def inverse_flow(
    points_um: torch.Tensor,
    velocity_um: torch.Tensor,
    low_um: torch.Tensor,
    high_um: torch.Tensor,
) -> torch.Tensor:
    """The inverse of :func:`flow`: each step ``p = q + v_t(p) / steps``,
    first field first, solved by fixed-point sweeps from ``q``."""
    steps, dims = int(velocity_um.shape[1]), int(points_um.shape[-1])
    span = (high_um - low_um).clamp_min(1e-9)
    lead = (points_um.shape[0],) + (1,) * (dims - 1)
    held = points_um
    for step in range(steps):
        start = held
        for _ in range(FLOW.inverse_sweeps):
            unit = ((held - low_um) / span * 2.0 - 1.0).reshape(*lead, -1, dims)
            read = F.grid_sample(
                velocity_um[:, step],
                unit,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            held = start + read.reshape(read.shape[0], dims, -1).transpose(1, 2) / steps
    return held


def kernel_spectrum(
    grid: tuple[int, ...],
    spacing_um: tuple[float, ...],
    kernel_um: float,
    power: float,
    device: Any,
    dtype: torch.dtype,
) -> torch.Tensor:
    """The finite-difference ``(1 - a^2 Laplacian)^(-power)`` on a real FFT
    of *grid* (``a`` is *kernel_um*):
    ``(1 + 2 a^2 sum((1 - cos(2 pi k / n)) / spacing^2))^(-power)``. At the
    regularizer's power it is the square root of the smoothing kernel
    (STalign's ``K`` is its square); at twice a power, a kernel itself."""
    symbol = torch.ones((), dtype=torch.float64)
    last = len(grid) - 1
    for axis, (count, spacing) in enumerate(zip(grid, spacing_um, strict=True)):
        kept = count // 2 + 1 if axis == last else count
        wave = torch.arange(kept, dtype=torch.float64) / count
        bend = (1.0 - torch.cos(2.0 * math.pi * wave)) / spacing**2
        shape = [1] * len(grid)
        shape[axis] = kept
        symbol = symbol + 2.0 * kernel_um**2 * bend.reshape(shape)
    return (symbol ** (-power)).to(dtype=dtype, device=device)
