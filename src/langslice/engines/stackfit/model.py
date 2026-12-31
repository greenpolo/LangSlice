"""The placement of a whole stack as torch parameters: :class:`StackPlacement`.

One model holds where every section is cut and how it lies in its plane, as
the job stores them: a position along the slicing axis per section (a straight
depth line, ``start_mm + spacing_mm * k``, plus an offset of each section from
it), the stack's cutting angles ``(pitch_deg, yaw_deg)`` and each section's
in-plane map from its fixed image grid pixels to native atlas pixels (2x3). It starts
from the job's placement; the loss and the loop are the script's, and nothing
is written until ``job.write(model.registrations(), angles=model.angles)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from langslice.engines.stackfit.geometry import PlaneFrame, plane_to_um
from langslice.job.registration import Registration
from langslice.job.section import Section


class StackPlacement:
    """The stack's placement as parameters (:meth:`parameters` for an optimizer).

    Parameters
    ----------
    sections
        The sections, in cutting order (the line's ``k`` is the index here).

    Attributes
    ----------
    start_mm, spacing_mm
        The depth line.
    offset_mm
        ``(n,)``: each section's position off the line (starts at where the
        job holds it).
    angles_deg
        ``(2,)``: the stack's pitch and yaw.
    matrix, shift
        ``(n, 2, 2)`` and ``(n, 2)``: each section's fixed image grid to native-pixel
        map, apart (``linear`` puts them together): a shift is in native
        pixels and wants a far larger step than the matrix.
    """

    def __init__(self, sections: Sequence[Section], *, device: Any = "cpu") -> None:
        if not sections:
            raise ValueError("a stack placement needs at least one section")
        self.sections = list(sections)
        first = self.sections[0]
        self.frame = PlaneFrame.of(first.plane.atlas, first.plane.plane)
        held = np.array([float(s.position_mm or 0.0) for s in self.sections])
        k = np.arange(len(held), dtype=np.float64)
        spacing, start = np.polyfit(k, held, 1) if len(held) > 1 else (0.0, float(held[0]))
        self.start_mm = _parameter(start, device)
        self.spacing_mm = _parameter(spacing, device)
        self.offset_mm = _parameter(held - (start + spacing * k), device)
        self.angles_deg = _parameter(np.asarray(first.angles, dtype=np.float64), device)
        held_linear = np.stack([s.fixed_to_moving for s in self.sections])
        self.matrix = _parameter(held_linear[:, :, :2], device)
        self.shift = _parameter(held_linear[:, :, 2], device)
        self.start_matrix = self.matrix.detach().clone()
        self.index = torch.as_tensor(k, dtype=torch.float32, device=device)

    def parameters(self) -> list[torch.nn.Parameter]:
        """Every parameter, for ``torch.optim.Adam(model.parameters())``; give them in groups
        to step each at its own rate."""
        return [
            self.start_mm,
            self.spacing_mm,
            self.offset_mm,
            self.angles_deg,
            self.matrix,
            self.shift,
        ]

    def drift(self) -> torch.Tensor:
        """``(n,)``: how far each section's in-plane matrix has moved from
        where it started, relative to its scale (squared): a loss that lets
        the matrices free without it lets a damaged or partial section
        stretch over the atlas.
        """
        scale = self.start_matrix.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        return ((self.matrix - self.start_matrix) / scale).square().sum(dim=(1, 2))

    @property
    def linear(self) -> torch.Tensor:
        """``(n, 2, 3)``: each section's fixed image grid to native-pixel map."""
        return torch.cat([self.matrix, self.shift[..., None]], dim=-1)

    @property
    def positions_mm(self) -> torch.Tensor:
        """``(n,)``: each section's position along the slicing axis."""
        return self.start_mm + self.spacing_mm * self.index + self.offset_mm

    def to_um(self) -> torch.Tensor:
        """``(n, 3, 3)``: each section's native pixel to atlas micrometres."""
        return plane_to_um(self.frame, self.positions_mm, self.angles_deg[0], self.angles_deg[1])

    def native(self, fit_xy: torch.Tensor) -> torch.Tensor:
        """``(n, ..., 2)``: fixed image grid pixels *fit_xy* in native atlas pixels."""
        flat = fit_xy.reshape(fit_xy.shape[0], -1, 2)
        moved = flat @ self.matrix.transpose(1, 2) + self.shift[:, None, :]
        return moved.reshape(fit_xy.shape)

    def points(self, fit_xy: torch.Tensor, native: torch.Tensor | None = None) -> torch.Tensor:
        """``(n, ..., 3)``: fixed image grid pixels *fit_xy* (``StackImages.fit_xy``)
        in atlas micrometres. *native* replaces the in-plane map with native
        pixels of the script's own (a warp added to :meth:`native`).
        """
        at = self.native(fit_xy) if native is None else native
        flat = at.reshape(at.shape[0], -1, 2)
        to_um = self.to_um()
        um = flat @ to_um[:, :, :2].transpose(1, 2) + to_um[:, None, :, 2]
        return um.reshape(*at.shape[:-1], 3)

    def in_plane(self, points_um: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(n, ..., 2)`` and ``(n, ...)``: the native atlas pixels of the
        nearest point of each section's plane to *points_um* ``(n, ..., 3)``,
        and how far off the plane each point lies, micrometres. A 3-D warp
        moves a section's points off its plane; a section's deformation is
        the part on it (``warp_registrations`` takes the pixels).
        """
        to_um = self.to_um()
        axes = to_um[:, :, :2]
        flat = points_um.reshape(points_um.shape[0], -1, 3) - to_um[:, None, :, 2]
        onto = torch.linalg.solve(axes.transpose(1, 2) @ axes, axes.transpose(1, 2))
        native = flat @ onto.transpose(1, 2)
        off = (flat - native @ axes.transpose(1, 2)).norm(dim=-1)
        return native.reshape(*points_um.shape[:-1], 2), off.reshape(points_um.shape[:-1])

    @property
    def angles(self) -> tuple[float, float]:
        """The stack's cutting angles as plain numbers, for ``job.write``."""
        pitch, yaw = (float(v) for v in self.angles_deg.detach().cpu())
        return pitch, yaw

    def registrations(self, *, note: str = "stack fit") -> list[Registration]:
        """Each section's position and in-plane transform as registrations, the
        transform held at the section's new plane (its picture draws there):
        ``job.write(model.registrations(), angles=model.angles)``.
        """
        positions = self.positions_mm.detach().cpu().numpy().astype(np.float64)
        linear = self.linear.detach().cpu().numpy().astype(np.float64)
        angles = self.angles
        made: list[Registration] = []
        for section, position in zip(self.sections, positions, strict=True):
            made.append(section.placed_at(float(position)))
        for section, position, matrix in zip(self.sections, positions, linear, strict=True):
            made.append(
                section.transform_from(
                    matrix, note=note, position_mm=float(position), angles=angles
                )
            )
        return made


def _parameter(values: Any, device: Any) -> torch.nn.Parameter:
    return torch.nn.Parameter(
        torch.as_tensor(np.asarray(values), dtype=torch.float32, device=device)
    )
