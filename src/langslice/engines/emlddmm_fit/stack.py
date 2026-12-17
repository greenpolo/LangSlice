"""The stack emlddmm fits: what each section contributes, read onto the stack's grid, and the
lattice each section's map is read back on."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import blocks
from langslice.engines.candidates import NO_MASK, SCRIPT_MASK
from langslice.engines.emlddmm_fit.settings import (
    ANGLE_TOLERANCE_DEG,
    GEOMETRY,
    LATTICE_PX,
    MEMORY,
    NEEDS_TRANSFORM,
    OPTIONS,
)
from langslice.engines.pixels import area_average, placed_outline, sample_pixels, slide_level
from langslice.job.context import ToolContext
from langslice.job.masks import damage_zone
from langslice.job.proposal import digest_now
from langslice.job.section import Section


def _unit(v: np.ndarray) -> np.ndarray:
    """Return a vector scaled to length one."""
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


@dataclass(frozen=True)
class _Section:
    """What one section contributes to the stack: its registration, plane, images and weights."""

    view: Section
    digest: str
    placed: np.ndarray
    applied: np.ndarray | None
    size: tuple[int, int]
    white_slide: bool
    soft: np.ndarray | None
    resolved: str
    inputs: dict[str, Any]
    down: np.ndarray
    down_scale: tuple[float, float]
    centre: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    to_plane: np.ndarray
    from_plane: np.ndarray
    shift_um: np.ndarray
    outline: np.ndarray
    damage: np.ndarray | None

    @property
    def id(self) -> str:
        """Return the section's filename."""
        return self.view.id

    def registered(self, pts: np.ndarray) -> np.ndarray:
        """Carry fixed image grid pixels ``(..., 2)`` through the current registration to native
        pixels."""
        if self.applied is not None:
            return sample_pixels(self.applied, pts).astype(np.float64)
        inv = np.linalg.inv(self.placed)
        return np.asarray(pts, np.float64) @ inv[:2, :2].T + inv[:2, 2]

    def unregistered(self, p: np.ndarray) -> np.ndarray:
        """Carry native atlas pixels to the fixed image grid pixels the registration sends there."""
        lin = self.placed[:2, :2]
        g = p @ lin.T + self.placed[:2, 2]
        if self.applied is None:
            return g
        for _ in range(GEOMETRY.fixed_point_steps):
            g = g - (self.registered(g) - p) @ lin.T
        return g

    def plane_um(self, p: np.ndarray) -> np.ndarray:
        """Carry native atlas pixels to in-plane um (column, row) about the plane's centre."""
        flat = np.asarray(p, np.float64).reshape(-1, 2).T
        return (self.to_plane @ flat).T.reshape(p.shape) + self.shift_um

    def native_from_atlas(
        self, atlas_um: np.ndarray, shape: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Carry atlas um ``(N, 3)`` to native pixels of the section's plane, and the um off it."""
        d = np.asarray(atlas_um, np.float64) - self.centre
        uv = np.stack([d @ self.dx, d @ self.dy], -1)
        normal = _unit(np.cross(self.dy, self.dx))
        return ((uv - self.shift_um) @ self.from_plane.T).reshape(*shape, 2), d @ normal


@dataclass(frozen=True)
class Ask:
    """What a call asks of the stack: the ``names`` of its sections, ``slot_um``,
    the ``section_image``, ``atlas_image`` and further ``extra_images``, whether every section must
    have a transform (``need_transform``) and each masked section's fixed image grid weights
    (``masks``).
    """

    names: list[str]
    slot_um: float
    section_image: str
    atlas_image: str
    need_transform: bool
    extra_images: tuple[str, ...] = ()
    masks: dict[str, np.ndarray] = field(default_factory=dict)


def _read_section(view: Section, ask: Ask) -> _Section:
    """Read one section: registration, plane, image in [0, 1], tissue and damage."""
    sid = view.id
    digest = digest_now(view.reach, view.reach.records.get(sid))
    resolved = blocks.resolved_name(view, ask.atlas_image)
    labels = np.asarray(blocks.moving_image(view, "annotation").array)
    placed = blocks.placed_matrix(view)
    grey = blocks.fixed_image(view, ask.section_image)
    gh, gw = grey.shape
    slide = slide_level(grey)
    unit = 255.0 if grey.max() > GEOMETRY.byte_range else 1.0
    plane = blocks.planes_of(view)
    px_um = float(np.mean(plane.px_um)) / float(np.sqrt(abs(np.linalg.det(placed[:2, :2]))))
    outline = placed_outline(labels, placed, (gw, gh))
    applied = blocks.applied_map(view)
    zone = damage_zone(view)
    planes = [
        (grey / unit).astype(np.float32),
        *blocks.extra_channels(view, ask.extra_images, outline),
    ]
    downs = [area_average(plane, OPTIONS.section_um / px_um) for plane in planes]
    down = np.stack([held for held, _scale in downs])
    scale = downs[0][1]
    given = ask.masks.get(sid)
    soft = None if given is None else area_average(given, OPTIONS.section_um / px_um)[0]
    m = plane.pixel_to_um()
    px_x, px_y = plane.px_um
    rows, columns = plane.grid_shape
    dx, dy = m[:, 0] / px_x, m[:, 1] / px_y
    centre = m @ np.array([(columns - 1) / 2.0, (rows - 1) / 2.0, 1.0])
    to_plane = np.array([[dx @ m[:, 0], dx @ m[:, 1]], [dy @ m[:, 0], dy @ m[:, 1]]])
    return _Section(
        view=view,
        digest=digest,
        placed=placed,
        applied=None if applied is None else np.asarray(applied, np.float32),
        size=(gw, gh),
        white_slide=slide / unit > GEOMETRY.white_slide,
        soft=soft,
        resolved=resolved,
        inputs=blocks.inputs_block(
            view,
            section_image=ask.section_image,
            atlas_image=ask.atlas_image,
            mask=NO_MASK if given is None else SCRIPT_MASK,
            brightness="as it is, 0-1",
            extra_images=ask.extra_images,
        ),
        down=down,
        down_scale=scale,
        centre=centre,
        dx=dx,
        dy=dy,
        to_plane=to_plane,
        from_plane=np.linalg.inv(to_plane),
        shift_um=np.array([dx @ (m[:, 2] - centre), dy @ (m[:, 2] - centre)]),
        outline=outline,
        damage=None if zone is None else np.asarray(zone, bool),
    )


@dataclass(frozen=True)
class Placed:
    """One section on the stack: the ``section``, its plane centre's place in the stack's (column,
    row) um (``offset_um``) and its ``slot``.
    """

    section: _Section
    offset_um: np.ndarray
    slot: int

    @property
    def id(self) -> str:
        """Return the section's filename."""
        return self.section.id


@dataclass(frozen=True)
class Stack:
    """The stack of the placed sections: geometry, slots and images on the stack grid.

    ``sections`` run along the slicing axis; ``refused`` could not enter, each with its refusal.
    ``normal``, ``dx``, ``dy`` are the cutting direction and the column and row directions;
    ``origin_um`` is the most anterior plane's centre (atlas um); ``spacing_um`` the slot spacing,
    ``slot_um`` the one asked for, ``n_slots`` their number; ``tilt_deg`` the largest angle
    between two planes; ``rows_um`` and ``cols_um`` the grid's coordinates; ``images``
    ``(channels, slots, rows, cols)`` and ``weights`` ``(slots, rows, cols)`` the sections and
    where they hold data; ``memory_gb`` the estimate; ``weight_um`` the thickness one section
    stands for; ``white_slide`` of the first section; ``resolved`` the atlas image used;
    ``section_um`` the grid's pixel.
    """

    sections: list[Placed]
    refused: list[tuple[str, RefusedError]]
    normal: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    origin_um: np.ndarray
    spacing_um: float
    slot_um: float
    n_slots: int
    tilt_deg: float
    rows_um: np.ndarray
    cols_um: np.ndarray
    images: np.ndarray
    weights: np.ndarray
    memory_gb: float
    weight_um: float
    white_slide: bool
    resolved: str
    section_um: float

    @property
    def rotation(self) -> np.ndarray:
        """Return the stack's axes as rows: slot, row and column direction in atlas um."""
        return np.stack([self.normal, self.dy, self.dx])

    @property
    def slot_depths_um(self) -> np.ndarray:
        """Return each slot's coordinate along the slicing axis, um."""
        return np.arange(self.n_slots) * self.spacing_um

    def fixed_image(self) -> Image:
        """The stack as ``StackLDDMMRegistration``'s fixed image: physical axes (depth, row,
        column) um along array axes 0, 1 and 2, the channels last."""
        return volume(
            np.moveaxis(np.asarray(self.images, np.float64), 0, -1),
            [self.slot_depths_um, self.rows_um, self.cols_um],
        )


def volume(values: np.ndarray, axes: list[np.ndarray]) -> Image:
    """A 3-D image whose physical axis ``k`` runs along array axis ``k`` at the coordinates
    *axes* (each evenly spaced), as ``StackLDDMMRegistration`` takes it."""
    affine = np.zeros((4, 4))
    affine[3, 3] = 1.0
    for k, axis in enumerate(axes):
        affine[k, 2 - k] = float(axis[1] - axis[0]) if len(axis) > 1 else 1.0
        affine[k, 3] = float(axis[0])
    return Image(values, affine)


def _slots(depths: np.ndarray, slot_um: float, cos: float) -> tuple[np.ndarray, float]:
    """Snap depths to slots ``slot_um * cos`` apart: the slot of each and that spacing."""
    spacing = slot_um * cos
    return np.rint(depths / spacing).astype(np.intp), spacing


def _separating(depths: np.ndarray, cos: float) -> str:
    """Words naming the slot sizes that keep every section in a slot of its own."""
    held = np.sort(np.asarray(depths, dtype=np.float64))
    for slot in np.arange(MEMORY.search_step_um, MEMORY.search_max_um, MEMORY.search_step_um):
        snapped = _slots(held, float(slot), cos)[0]
        if len(set(snapped.tolist())) == len(held):
            continue
        finest = float(slot) - MEMORY.search_step_um
        return (
            f"a slot_um of {finest:g} or less keeps every section in its own slot"
            if finest > 0
            else "two sections lie at almost one depth: move or leave one of them out"
        )
    return "use a finer slot_um"


def _memory_gb(n_slots: int, ny: int, nx: int, dtype: str) -> float:
    """Estimate the memory of a stack of ``n_slots`` slots of ``ny`` x ``nx`` pixels."""
    megavoxels = n_slots * ny * nx / 1e6
    return megavoxels * MEMORY.gb_per_megavoxel / (2.0 if dtype == "float32" else 1.0)


def _left_out(refused: list[tuple[str, RefusedError]]) -> list[dict[str, Any]]:
    """The sections that could not enter, as a reply names them."""
    return [{"id": sid, "why": exc.code, "message": exc.message} for sid, exc in refused]


def _gather(ctx: ToolContext, ask: Ask) -> tuple[list[_Section], list[tuple[str, RefusedError]]]:
    """Read every section that can enter the stack; a section that cannot (no placement) is left
    out with its reason."""
    refused: list[tuple[str, RefusedError]] = []
    sections: list[_Section] = []
    for view in [ctx.section(name) for name in ask.names]:
        try:
            if ask.need_transform and view.affine is None:
                raise RefusedError(RefusalCode.PRECONDITION, NEEDS_TRANSFORM)
            section = _read_section(view, ask)
        except RefusedError as exc:
            if exc.code == RefusalCode.BAD_ARGUMENT:
                raise
            refused.append((view.id, exc))
            continue
        sections.append(section)
    if len(sections) < 2:
        raise RefusedError(
            RefusalCode.PRECONDITION,
            "emlddmm fits a stack: at least two sections with "
            "positions" + (" and transforms" if ask.need_transform else ""),
            left_out=_left_out(refused),
        )
    return sections, refused


@dataclass(frozen=True)
class _Axes:
    """Hold the one cutting direction of a stack and how far its sections' planes differ."""

    dx: np.ndarray
    dy: np.ndarray
    normal: np.ndarray
    tilt_deg: float


def _cutting_axes(sections: list[_Section]) -> _Axes:
    """Find the stack's one cutting direction; refuse a stack whose planes differ."""
    dxs, dys = (np.array([_unit(getattr(s, k)) for s in sections]) for k in ("dx", "dy"))
    dx, dy = _unit(dxs.mean(0)), _unit(dys.mean(0))
    dy = _unit(dy - (dy @ dx) * dx)
    cosine = float(np.clip(min((dxs @ dx).min(), (dys @ dy).min()), -1, 1))
    tilt = max(math.degrees(math.acos(cosine)), 0.0)
    if tilt > ANGLE_TOLERANCE_DEG:
        raise RefusedError(
            RefusalCode.PRECONDITION,
            f"the sections' planes differ by {tilt:.1f} degrees: "
            "emlddmm needs one cutting angle for the stack",
        )
    return _Axes(dx, dy, _unit(np.cross(dy, dx)), tilt)


def _footprint_axes(
    sections: list[_Section], offsets: np.ndarray, section_um: float
) -> tuple[np.ndarray, np.ndarray]:
    """The stack grid's column and row coordinates: the union of the sections' footprints with a
    margin, on a grid ``section_um`` apart."""
    n = GEOMETRY.edge_samples
    corners = []
    for section, off in zip(sections, offsets, strict=True):
        w, h = section.size
        along_w, along_h = np.linspace(0, w - 1, n), np.linspace(0, h - 1, n)
        edge = np.concatenate(
            [
                np.stack([along_w, np.zeros(n)], 1),
                np.stack([along_w, np.full(n, h - 1.0)], 1),
                np.stack([np.zeros(n), along_h], 1),
                np.stack([np.full(n, w - 1.0), along_h], 1),
            ]
        )
        corners.append(section.plane_um(section.registered(edge)) + off)
    all_corners = np.concatenate(corners)
    margin = GEOMETRY.margin_pixels * section_um
    lo = np.floor(all_corners.min(0) / section_um) * section_um - margin
    hi = np.ceil(all_corners.max(0) / section_um) * section_um + margin
    cols = np.arange(lo[0], hi[0] + 1e-6, section_um)
    rows = np.arange(lo[1], hi[1] + 1e-6, section_um)
    return cols, rows


def _check_fits(
    sections: list[_Section],
    slots: np.ndarray,
    depths: np.ndarray,
    cos: float,
    shape: tuple[int, int],
    slot_um: float,
) -> float:
    """Refuse a stack with two sections in a slot or one that needs more memory than the limit;
    return the memory it needs, GB."""
    ny, nx = shape
    n_slots = int(slots.max()) + 1
    memory = _memory_gb(n_slots, ny, nx, OPTIONS.dtype)
    taken: dict[int, str] = {}
    for k, section in zip(slots.tolist(), sections, strict=True):
        if k in taken:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"{taken[k]} and {section.id} share a {slot_um:g} um "
                f"slot; {_separating(depths, cos)} (or leave one of them out)",
            )
        taken[k] = section.id
    limit = OPTIONS.memory_limit_gb
    if memory <= limit:
        return memory
    fits = next(
        (
            float(s)
            for s in np.arange(slot_um, MEMORY.search_max_um, MEMORY.search_step_um)
            if _memory_gb(int(_slots(depths, float(s), cos)[0].max()) + 1, ny, nx, OPTIONS.dtype)
            <= limit
        ),
        None,
    )
    advice = "fewer sections or a smaller field"
    if fits is not None:
        shared = len(set(_slots(depths, fits, cos)[0].tolist())) != len(sections)
        advice = f"a slot_um of {fits:g} or more would fit" + (
            ", but then two sections share a slot: leave some sections out" if shared else ""
        )
    raise RefusedError(
        RefusalCode.BAD_ARGUMENT,
        f"{n_slots} slots of {ny} x {nx} pixels "
        f"need about {memory:.0f} GB, over the {limit:g} GB limit; {advice}",
        estimate_gb=round(memory, 1),
    )


def _paint(
    section: _Section,
    offset: np.ndarray,
    cols: np.ndarray,
    rows: np.ndarray,
    image: np.ndarray,
    weight: np.ndarray,
) -> None:
    """Paint one section onto its slot's image and weight."""
    mesh_x, mesh_y = np.meshgrid(cols, rows)
    uv = np.stack([mesh_x - offset[0], mesh_y - offset[1]], -1) - section.shift_um
    p = uv @ section.from_plane.T
    g = section.unregistered(p)
    sx, sy = section.down_scale
    at = (g + 0.5) / np.array([sx, sy]) - 0.5
    w, h = section.size
    inside = (
        (g[..., 0] >= -0.5) & (g[..., 0] <= w - 0.5) & (g[..., 1] >= -0.5) & (g[..., 1] <= h - 0.5)
    )
    for channel, plane in enumerate(section.down):
        blank = float(section.white_slide) if channel == 0 else 0.0
        image[channel] = np.where(inside, sample_pixels(plane, at), blank)
    keep = inside.copy()
    if section.damage is not None:
        keep &= ~(sample_pixels(section.damage.astype(np.uint8), p, cv2.INTER_NEAREST) > 0)
    weight[:] = keep
    if section.soft is not None:
        weight *= np.clip(sample_pixels(section.soft, at), 0.0, 1.0)


def build_stack(ctx: ToolContext, ask: Ask) -> Stack:
    """The stack of the placed sections: geometry, slots, memory check, images on the stack grid."""
    if not ask.slot_um > 0:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "slot_um is a positive number of micrometres")
    gathered, refused = _gather(ctx, ask)
    axes = _cutting_axes(gathered)
    centres = np.array([s.centre for s in gathered])
    order = np.argsort(centres @ axes.normal)
    sections = [gathered[i] for i in order]
    centres = centres[order]
    origin = centres[0]
    rel = centres - origin
    far = rel[-1]
    cos = abs(float(_unit(far) @ axes.normal)) if np.linalg.norm(far) > 0 else 1.0
    depths = rel @ axes.normal
    slots, spacing = _slots(depths, ask.slot_um, cos)
    offsets = np.stack([rel @ axes.dx, rel @ axes.dy], 1)
    cols, rows = _footprint_axes(sections, offsets, OPTIONS.section_um)
    memory = _check_fits(sections, slots, depths, cos, (len(rows), len(cols)), ask.slot_um)
    n_slots = int(slots.max()) + 1
    gap = float(slots.max() - slots.min()) * spacing / max(len(sections) - 1, 1)
    thick = gap if OPTIONS.section_weight is None else OPTIONS.section_weight
    channels = len(sections[0].down)
    images = np.zeros((channels, n_slots, len(rows), len(cols)), np.float32)
    weights = np.zeros((n_slots, len(rows), len(cols)), np.float32)
    placed = []
    for section, off, k in zip(sections, offsets, slots, strict=True):
        _paint(section, off, cols, rows, images[:, k], weights[k])
        placed.append(Placed(section, off, int(k)))
    return Stack(
        sections=placed,
        refused=refused,
        normal=axes.normal,
        dx=axes.dx,
        dy=axes.dy,
        origin_um=origin,
        spacing_um=spacing,
        slot_um=float(ask.slot_um),
        n_slots=n_slots,
        tilt_deg=axes.tilt_deg,
        rows_um=rows,
        cols_um=cols,
        images=images,
        weights=weights,
        memory_gb=memory,
        weight_um=thick,
        white_slide=sections[0].white_slide,
        resolved=sections[0].resolved,
        section_um=OPTIONS.section_um,
    )


@dataclass(frozen=True)
class Lattice:
    """Where one section's map is read: a ``shape`` ``(rows, cols)`` lattice of fixed image grid
    ``pixels`` (x, y), carried through the section's current registration to ``native`` atlas pixels
    and to ``points`` on the stack, ``(n, 2)`` (row, col) um.
    """

    shape: tuple[int, int]
    pixels: np.ndarray
    native: np.ndarray
    points: np.ndarray


def lattice_of(placed: Placed) -> Lattice:
    """Lay the lattice the map is read on over one section, :data:`LATTICE_PX` apart."""
    section = placed.section
    w, h = section.size
    nw, nh = int(math.ceil((w - 1) / LATTICE_PX)) + 1, int(math.ceil((h - 1) / LATTICE_PX)) + 1
    xs, ys = np.linspace(0, w - 1, nw), np.linspace(0, h - 1, nh)
    pixels = np.stack(np.meshgrid(xs, ys), -1)
    native = section.registered(pixels)
    uv = section.plane_um(native) + placed.offset_um
    return Lattice((nh, nw), pixels, native, np.stack([uv[..., 1].ravel(), uv[..., 0].ravel()], -1))


def expand(native: np.ndarray, w: int, h: int) -> np.ndarray:
    """A map read on the lattice ``(nh, nw, 2)`` as a full fixed image grid map ``(h, w, 2)``."""
    nh, nw = native.shape[:2]
    xs = (np.arange(w) * (nw - 1) / max(w - 1, 1)).astype(np.float32)
    ys = (np.arange(h) * (nh - 1) / max(h - 1, 1)).astype(np.float32)
    mx, my = np.meshgrid(xs, ys)
    return sample_pixels(native.astype(np.float32), np.stack([mx, my], -1)).astype(np.float64)


def weights_on_grid(stack: Stack, placed: Placed, stack_weights: np.ndarray) -> np.ndarray:
    """One slot of the fit's matching weights as a float16 weight map on the section's fixed image
    grid."""
    section = placed.section
    w, h = section.size
    gxy = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).astype(np.float64)
    uv = section.plane_um(section.registered(gxy)) + placed.offset_um
    ix = ((uv[..., 0] - stack.cols_um[0]) / stack.section_um).astype(np.float32)
    iy = ((uv[..., 1] - stack.rows_um[0]) / stack.section_um).astype(np.float32)
    got = sample_pixels(stack_weights.astype(np.float32), np.stack([ix, iy], -1))
    return np.clip(got, 0.0, 1.0).astype(np.float16)
