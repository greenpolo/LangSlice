"""LDDMM's transform, the flow of time-varying velocity fields: :class:`VelocityField`.

Every point is carried along a velocity field for a unit of time, in a few
steps; a smooth field moves neighbours together, so the composed transform
bends without folding or tearing, and a bend many kernel widths large needs
more steps. It maps points of the fixed image (the section) to points of the
moving image (the atlas), as ITK's do. The parameters are not the velocities
but what a smoothing kernel turns into them (``whitened_velocity``), so a
plain gradient step is LDDMM's smoothed one; the kernel is the inverse of
``(1 - kernel_um^2 * Laplacian)^power``, and the regularizer charges square
micrometres: a shift of ``d`` micrometres of everything costs ``d * d``.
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
from langslice.runtime.slots import making_fft_plans


@dataclass(frozen=True)
class _Flow:
    """How fields flow. A 2-D flow with a gradient to its one field splits its points into
    interleaved sets (from *stripe_points* points), each reading its own copy of the field, while
    those copies take at most *stripe_bytes*. On the GPU, at most *stripes* sets: the gradient
    then sums into separate copies instead of every point adding into the same few grid nodes at
    once, which made ``grid_sample``'s backward 20 times slower than its forward. On the CPU, one
    set per torch thread, since the CPU's ``grid_sample`` and its backward run one image's points
    on one thread (:func:`bilinear_read` splits a plain read the same way).
    """

    steps: int = 5
    power: float = 2.0
    spacing_kernels: float = 0.5
    margin_kernels: float = 2.0
    grid_tolerance: float = 1e-9
    inverse_sweeps: int = 30
    points_per_block: int = 1 << 18
    stripes: int = 24
    stripe_points: int = 1 << 16
    stripe_bytes: int = 16 << 20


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
    position field STalign's ``v_to_phii`` integrates. A point off the grid
    moves as the nearest node does.
    """
    stripes = _stripes(points_um, velocity_um, low_um, high_um)
    if stripes > 1:
        moved = _StripedFlow.apply(points_um, velocity_um, low_um, high_um, stripes)
        assert isinstance(moved, torch.Tensor)
        return moved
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


class _StripedFlow(torch.autograd.Function):
    """:func:`flow` of ``(1, m, 2)`` points through one 2-D field, the points split into
    interleaved sets that each read their own copy of the field (:data:`FLOW`), with the
    gradient carried back through each step's ``grid_sample`` by hand.

    Between reads the sets are held as :func:`_sets` lays them out, each component a contiguous
    row: on the CPU an operation between points stored ``(x, y)`` by ``(x, y)`` and a bound of two
    numbers loops two elements at a time, seven times slower than over a row, and those
    operations were more of a CPU flow than its reads. Each point's numbers are those of the
    unstriped flow.
    """

    @staticmethod
    def forward(
        ctx: Any,
        points_um: torch.Tensor,
        velocity_um: torch.Tensor,
        low_um: torch.Tensor,
        high_um: torch.Tensor,
        stripes: int,
    ) -> torch.Tensor:
        steps, count = int(velocity_um.shape[1]), int(points_um.shape[1])
        span = (high_um - low_um).clamp_min(1e-9)
        held = _sets(points_um, stripes)
        low, across = low_um.reshape(1, 2, 1, 1), span.reshape(1, 2, 1, 1)
        units: list[torch.Tensor] = []
        for step in reversed(range(steps)):
            unit = (held - low).div_(across).mul_(2.0).sub_(1.0).movedim(1, -1).contiguous()
            field = velocity_um[:, step].expand(stripes, -1, -1, -1)
            read = F.grid_sample(
                field, unit, mode="bilinear", padding_mode="border", align_corners=True
            )
            held = held - read.div_(steps)
            units.append(unit)
        ctx.save_for_backward(velocity_um, span, *units)
        ctx.shape = (stripes, count)
        return _whole(held, count)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        velocity_um, span, *units = ctx.saved_tensors
        stripes, count = ctx.shape
        steps = int(velocity_um.shape[1])
        want_points, want_velocity = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        held = _sets(grads[0], stripes)
        back = (2.0 / span).reshape(1, 2, 1, 1)
        velocity = torch.zeros_like(velocity_um) if want_velocity else None
        for index, step in enumerate(range(steps)):
            unit = units[steps - 1 - index]
            field = velocity_um[:, step].expand(stripes, -1, -1, -1)
            needs_grid = want_points or index < steps - 1
            into_field, into_unit = torch.ops.aten.grid_sampler_2d_backward(
                held / -steps, field, unit, 0, 1, True, [want_velocity, needs_grid]
            )
            if velocity is not None:
                velocity[:, step] = into_field.sum(0, keepdim=True)
            if needs_grid:
                held = held + into_unit.movedim(-1, 1).contiguous().mul_(back)
        return (_whole(held, count) if want_points else None), velocity, None, None, None


def _sets(points: torch.Tensor, stripes: int) -> torch.Tensor:
    """``(stripes, 2, 1, per)``: *points* ``(1, m, 2)`` split into *stripes* interleaved sets
    (point ``i`` in set ``i % stripes``, the last sets filled with zeros), each set's ``x`` and
    ``y`` a contiguous row.
    """
    per = -(-int(points.shape[1]) // stripes)
    held = F.pad(points, (0, 0, 0, per * stripes - int(points.shape[1])))
    return held.reshape(per, stripes, 2).permute(1, 2, 0).contiguous().reshape(stripes, 2, 1, per)


def _whole(sets: torch.Tensor, count: int) -> torch.Tensor:
    """``(1, count, 2)``: the points :func:`_sets` split, in their order again."""
    stripes, per = int(sets.shape[0]), int(sets.shape[-1])
    return sets.reshape(stripes, 2, per).permute(2, 0, 1).reshape(1, -1, 2)[:, :count]


def _stripes(
    points_um: torch.Tensor, velocity_um: torch.Tensor, low_um: torch.Tensor, high_um: torch.Tensor
) -> int:
    """How many interleaved sets :func:`flow` splits *points_um* into (:data:`FLOW`); 1 keeps
    them whole.
    """
    kind = velocity_um.device.type
    most = FLOW.stripes if kind == "cuda" else torch.get_num_threads() if kind == "cpu" else 1
    if (
        most <= 1
        or not (torch.is_grad_enabled() and velocity_um.requires_grad)
        or low_um.requires_grad
        or high_um.requires_grad
        or int(velocity_um.shape[0]) != 1
        or int(points_um.shape[-1]) != 2
        or int(points_um.shape[1]) < FLOW.stripe_points
    ):
        return 1
    copy = math.prod(int(n) for n in velocity_um.shape[2:]) * velocity_um.element_size()
    return max(1, min(most, FLOW.stripe_bytes // max(1, copy)))


def bilinear_read(image: torch.Tensor, unit: torch.Tensor) -> torch.Tensor:
    """``(1, channels, *shape)``: *image* ``(1, channels, *grid)`` read at *unit* ``(1, *shape,
    d)``, ``grid_sample``'s normalized coordinates (bilinear, border padding, corners aligned).
    On the CPU the points are split into one batch per torch thread, since the CPU's
    ``grid_sample`` and its backward run one image's points on one thread; each point reads the
    same pixels either way.
    """
    count = math.prod(int(n) for n in unit.shape[1:-1])
    batches = torch.get_num_threads() if image.device.type == "cpu" else 1
    if batches <= 1 or count < FLOW.stripe_points or int(image.shape[0]) != 1:
        return F.grid_sample(
            image, unit, mode="bilinear", padding_mode="border", align_corners=True
        )
    dims, channels = int(unit.shape[-1]), int(image.shape[1])
    per = -(-count // batches)
    flat = F.pad(unit.reshape(count, dims), (0, 0, 0, per * batches - count))
    grid = flat.reshape(batches, per, *(1,) * (dims - 1), dims)
    read = F.grid_sample(
        image.expand(batches, *image.shape[1:]),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    held = read.reshape(batches, channels, per).transpose(0, 1).reshape(channels, -1)[:, :count]
    return held.reshape(1, channels, *unit.shape[1:-1])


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
    dtype
        The torch dtype of the parameters (torch's default when None).

    Attributes
    ----------
    whitened_velocity
        ``(fields, steps, d, *grid)``, zero to start (the identity): the
        parameters to fit.
    in_um
        Whether the points are micrometres already (*unit_um* 1 on every
        axis): :meth:`transform_points` then flows them as they are, without
        multiplying and dividing every point by 1 at each step of a fit.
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
        self.in_um = all(unit == 1.0 for unit in units)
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
        self._make_fft_plans()

    def _make_fft_plans(self) -> None:
        """On a GPU, run the field's FFTs once, forward and backward, before any descent does.

        cuFFT makes the plan of each FFT size at its first use, and one made while another
        thread captures a CUDA graph fails and loses that capture
        (:func:`langslice.runtime.slots.making_fft_plans`): fits on several threads lost sections
        that way in their first steps. The plans made here are the ones :meth:`velocity` and its
        gradient use from then on.
        """
        if not self.whitened_velocity.is_cuda:
            return
        with making_fft_plans(self.whitened_velocity.device), torch.enable_grad():
            torch.autograd.grad(self.velocity().sum(), self.whitened_velocity)

    @classmethod
    def per_section(
        cls, placement: StackPlacement, *, kernel_um: float, **options: Any
    ) -> VelocityField:
        """One in-plane transform per section of *placement*, over the atlas
        plane's native pixels: ``field.native(placement.native(fit_xy))`` is
        each pixel's bent native position, as ``WarpField.native`` gives it,
        and ``warp_registrations`` gives it. *options* are the class's.
        """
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
        the rest lies). *options* are the class's.
        """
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
        """``(fields, steps, d, *grid)``: the velocity fields, micrometres per unit of time."""
        axes = tuple(range(-self.dims, 0))
        size = tuple(self.whitened_velocity.shape[-self.dims :])
        spectrum = torch.fft.rfftn(self.whitened_velocity, dim=axes) * self.root_kernel
        return torch.fft.irfftn(spectrum, s=size, dim=axes)

    def transform_points(self, points: torch.Tensor, *, on_grid: bool = False) -> torch.Tensor:
        """*points* ``(fields, ..., d)`` of the fixed image carried to the
        moving image, in their own units and shape; with one field, points
        of any shape. *on_grid* reads the flow composed on the velocity
        grid (:func:`composed_on_grid`) at the points rather than flowing each point.
        """
        shape = points.shape
        if self.fields > 1 and shape[0] != self.fields:
            raise ValueError(
                f"the transform holds {self.fields} fields; the points' first axis is one each"
            )
        flat = points.reshape(self.fields, -1, self.dims)
        if not self.in_um:
            flat = flat * self.unit_um
        if on_grid:
            moved = composed_on_grid(self.velocity(), self.low_um, self.high_um)
            carried = _read(moved, flat, self.low_um, self.high_um)
        else:
            carried = flow(flat, self.velocity(), self.low_um, self.high_um) - flat
        if not self.in_um:
            carried = carried / self.unit_um
        return points + carried.reshape(shape)

    def native(self, linear_native: torch.Tensor) -> torch.Tensor:
        """``(n, H, W, 2)``: *linear_native* bent by :meth:`per_section`."""
        return self.transform_points(linear_native)

    def regularization(self) -> torch.Tensor:
        """``(fields,)``: what the regularizer charges each transform, square micrometres."""
        squared = self.whitened_velocity.square().sum(dim=2)
        return squared.mean(dim=tuple(range(1, squared.dim())))

    def grid_transform(self, index: int = 0, *, frame: AffineTransform | None = None) -> Transform:
        """Transform *index* as :meth:`transform_points` reads it ``on_grid``."""
        with torch.no_grad():
            velocity = self.velocity()[index : index + 1]
            forward = composed_on_grid(velocity, self.low_um, self.high_um)[0]
            backward = composed_on_grid(velocity, self.low_um, self.high_um, inverse=True)[0]
        spacing = [float(v) for v in self.spacing_um]
        origin = [float(v) for v in self.low_um.detach().cpu()]

        def image(displacement: torch.Tensor) -> Image:
            held = displacement.detach().double().cpu().numpy()
            return Image.from_spacing(np.moveaxis(held, 0, -1), spacing, origin)

        held = self._to_um(frame)
        field = DisplacementField(image(forward), image(backward))
        return held.inverse() @ field @ held

    def transform(
        self, index: int = 0, *, frame: AffineTransform | None = None
    ) -> VelocityTransform:
        """Transform *index* (one of :attr:`fields`) as it stands, a
        :class:`VelocityTransform` of the field's own points, or of the points the
        affine *frame* takes to them and brings back.
        """
        return VelocityTransform(
            self.velocity()[index].detach().double().cpu().numpy(),
            tuple(float(v) for v in self.low_um.detach().cpu()),
            tuple(float(v) for v in self.high_um.detach().cpu()),
            self._to_um(frame),
        )

    def _to_um(self, frame: AffineTransform | None) -> AffineTransform:
        """The affine from the points (after *frame*, when given) to the field's micrometres."""
        unit = self.unit_um.detach().double().cpu().numpy()
        to_um = AffineTransform(np.diag([*unit, 1.0]))
        held = to_um if frame is None else to_um @ frame
        assert isinstance(held, AffineTransform)
        return held


class VelocityTransform(Transform):
    """The transform a fitted velocity field makes, ITK's ``Transform``:
    fixed points to moving points.

    *velocity* is ``(steps, d, *grid)`` in micrometres per unit of time over
    the box *low_um* to *high_um* (a node on each corner, :func:`flow`'s
    layout); *frame* (an affine, fixed points to the field's micrometres)
    carries a point there, the flow moves it, and *frame*'s inverse brings
    it back: a transform of the fixed space, so a registration's result is
    ``initial @ transform``. :meth:`inverse` flows the other way, each step
    solved by fixed-point sweeps.
    """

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
    """``(fields, m, d)``: *field* read linearly at *points* over the box *low* to *high*."""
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
    """``(fields, d, *grid)``: :func:`flow`'s displacement at the grid's nodes, composed on it."""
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
    first field first, solved by fixed-point sweeps from ``q``.
    """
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
    (STalign's ``K`` is its square).
    """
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
