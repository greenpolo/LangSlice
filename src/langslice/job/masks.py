"""What a fit compares, on both sides, as plain arrays: a section mask is a bool or 0..1
``(rows, cols)`` array on the section's fixed image grid, an atlas mask a bool array on a
native atlas plane (``planes.mask(regions)`` gives regions there). These functions make the
ones LangSlice knows how to make (regions, marked damage, tissue pieces) and widen, soften and
resample them; numpy, scipy and OpenCV do the rest."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from langslice.core.atlas.regions import RegionSet
from langslice.core.geometry.inversion import invert_px
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections.mask_shapes import disk, grown, hatched
from langslice.job.picture import Picture

if TYPE_CHECKING:
    from langslice.core.atlas.planes import AtlasPlanes
    from langslice.core.geometry.image import Image as Grid
    from langslice.job.registration import Registration
    from langslice.job.section import Section

PICTURE_MODE = "masks"
DAMAGE_MARGIN_MM = 0.1
"""The margin around marked damage the damage-aware fits leave out, mm at mouse size."""


def _grid_points(width: int, height: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    return np.stack([x, y], axis=-1)


def _shape(section: Section) -> tuple[int, int]:
    width, height = section.fixed_size
    return int(height), int(width)


def mask_weights(mask: Any, section: Section) -> np.ndarray:
    """*mask* (anything numpy reads as a bool or 0..1 ``(rows, cols)`` array on *section*'s fixed
    image grid, 1 in the mask) as float32 weights in 0..1; ``BAD_ARGUMENT`` for anything else.
    A pixel at least half in the mask is in it where a fit asks in or out."""
    try:
        values = np.asarray(mask, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "a section mask is a (rows, cols) array on the section's fixed image grid; "
            f"got {type(mask).__name__}",
        ) from exc
    if values.ndim != 2:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "a mask array is (rows, cols)")
    if values.shape != _shape(section):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            f"a fixed image grid mask is {_shape(section)}; got {values.shape}",
        )
    return np.clip(np.nan_to_num(values), 0.0, 1.0)


def region_mask(
    section: Section, regions: RegionSet, *, registration: Registration | None = None
) -> np.ndarray:
    """Bool ``(rows, cols)`` on *section*'s fixed image grid: the pixels the atlas *regions* fall
    on, through the section's registration or *registration*, hemisphere sides applied. On the
    atlas side the same regions are ``planes.mask(regions)``."""
    height, width = _shape(section)
    native = section.transform_points(
        _grid_points(width, height), src="fixed", dst="native", registration=registration
    )
    planes = section.plane_of(registration)
    covered = planes.mask(regions, xy=native, xy_per_plane=False)
    return np.asarray(covered, dtype=bool).reshape(height, width)


def damage_mask(section: Section, planes: AtlasPlanes | None = None) -> np.ndarray:
    """Bool ``(rows, cols)`` on the native atlas plane *planes* (the section's own by default):
    the damage marked on *section* (``mark_damage``: its regions, their sides applied, a side of
    the picture read through the section's placement). ``~damage_mask(s)`` is the atlas a fit of
    your own compares, and :func:`damage_zone` the zone LangSlice's fits leave out. Empty while
    nothing is marked."""
    from langslice.core.atlas.sampling import ANNOTATION
    from langslice.core.geometry.affine import IDENTITY_PARAMS
    from langslice.core.sections.damage import exclusions
    from langslice.job.section import linear_frame

    held = section.plane if planes is None else planes
    rows, cols = held.grid_shape
    shape = (int(rows), int(cols))
    record = section.reach.records.get(section.id)
    _, marked = exclusions(record)
    if not marked:
        return np.zeros(shape, dtype=bool)
    lost = RegionSet.of(section.reach.run.workspace.atlas, marked)
    identity = linear_frame(section.reach, record, IDENTITY_PARAMS)
    to_fit = identity.placement.plane_to_pixels(identity.spacing_mm)
    labels = np.asarray(held.sample(ANNOTATION, order=0)).reshape(shape)
    return np.asarray(lost.mask(labels, lost.sides_on(held, to_fit)), dtype=bool)


def damage_zone(section: Section, planes: AtlasPlanes | None = None) -> np.ndarray:
    """:func:`damage_mask` widened by :func:`damage_margin_um`, bool on the native atlas plane
    *planes* (the section's own by default): what LangSlice's fits leave out of the moving side.
    Empty while nothing is marked."""
    held = section.plane if planes is None else planes
    marked = damage_mask(section, held)
    if not marked.any():
        return marked
    return dilate(marked, damage_margin_um(section), um_per_px=float(min(held.px_um)))


def damage_margin_um(section: Section) -> float:
    """The margin LangSlice's damage-aware fits leave around marked damage, um at the atlas's
    brain size."""
    from langslice.core.atlas.brain_size import brain_scale

    return round(
        float(DAMAGE_MARGIN_MM * brain_scale(section.reach.run.workspace.atlas)) * 1000.0, 1
    )


def dilate(mask: Any, um: float, *, um_per_px: float) -> np.ndarray:
    """*mask* (a ``(rows, cols)`` array) widened by *um* micrometres, *um_per_px* its pixel size
    (``section.spacing_um`` on the fixed image grid, ``min(planes.px_um)`` on a native atlas
    plane); negative *um* erodes. A bool mask comes back bool, weights as float32 weights."""
    held = np.asarray(mask)
    widened = grown(held, float(um) / float(um_per_px))
    return widened >= 0.5 if held.dtype == bool else widened


def taper(mask: Any, um: float, *, um_per_px: float) -> np.ndarray:
    """Float32 weights: 1 in *mask* (its pixels at least half in), a raised cosine to 0 across
    *um* micrometres beyond it, *um_per_px* its pixel size. What a restricted fit's deformation
    is weighed by (``taper=`` of ``langslice.register`` and ``section.registration_from``):
    ``taper(dilate(region_mask(s, r), 300, um_per_px=s.spacing_um), 300,
    um_per_px=s.spacing_um)``."""
    from scipy import ndimage

    span = float(um) / float(um_per_px)
    if span <= 0:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "taper takes a width above 0 um")
    inside = np.asarray(mask, dtype=np.float32) >= 0.5
    distance = np.asarray(ndimage.distance_transform_edt(~inside), dtype=np.float64)
    step = np.clip(distance / span, 0.0, 1.0)
    return np.clip(0.5 * (1.0 + np.cos(np.pi * step)), 0.0, 1.0).astype(np.float32)


def mask_on(mask: Any, section: Section, grid: Grid) -> np.ndarray:
    """*mask* (a section mask on *section*'s fixed image grid) resampled onto *grid*, an image of
    the section's (``section.raster(...)``, a fixed image space's ``reference``, any size or
    orientation), float32 0 to 1."""
    import cv2

    weights = mask_weights(mask, section)
    height, width = int(grid.shape[0]), int(grid.shape[1])
    xy1 = np.concatenate([_grid_points(width, height), np.ones((height, width, 1))], axis=-1)
    to_px = 1000.0 / section.spacing_um
    fit = xy1 @ (np.diag([to_px, to_px, 1.0]) @ grid.affine).T
    return np.asarray(
        cv2.remap(
            weights,
            fit[..., 0].astype(np.float32),
            fit[..., 1].astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        ),
        dtype=np.float32,
    )


def pieces(
    section: Section,
    tissue: Any,
    *,
    min_area_mm2: float = 0.5,
    split_um: float = 0.0,
) -> list[np.ndarray]:
    """The separate pieces of *tissue* (a mask of your own on the fixed image grid; its
    connected parts of at least *min_area_mm2*), largest first, each a bool mask of that piece:
    a detached piece's own fit, or :func:`pieces_deformation`, starts from one. *split_um* above
    0 also splits pieces that touch through a bridge narrower than twice it: the tissue is eroded
    by a disc of that radius, the parts left of at least *min_area_mm2* are the pieces, and every
    tissue pixel goes to the piece nearest it. To split along a line of your own, set it out of
    *tissue* first.
    """
    import cv2

    inside = mask_weights(tissue, section) >= 0.5
    px_mm2 = (section.spacing_um / 1000.0) ** 2
    if split_um > 0:
        labels, count = _split_pieces(inside, split_um / section.spacing_um, min_area_mm2 / px_mm2)
    else:
        found, labels = cv2.connectedComponents(inside.astype(np.uint8), connectivity=8)
        count = int(found) - 1
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:] * px_mm2
    order = [int(k) + 1 for k in np.argsort(-sizes) if sizes[k] >= min_area_mm2]
    return [np.asarray(labels == k) for k in order]


def _split_pieces(inside: np.ndarray, radius_px: float, least_px: float) -> tuple[np.ndarray, int]:
    """``(labels, count)`` of *inside* split where a bridge is narrower than twice *radius_px*."""
    import cv2
    from scipy import ndimage

    tissue = inside.astype(bool)
    cores = cv2.erode(tissue.astype(np.uint8), disk(max(1.0, radius_px))).astype(bool)
    found, cut = cv2.connectedComponents(cores.astype(np.uint8), connectivity=8)
    labels = np.asarray(cut, dtype=np.int64)
    sizes = np.bincount(labels.ravel(), minlength=int(found))
    keep = sizes >= least_px
    keep[0] = False
    kept = np.where(keep[labels], labels, 0)
    if not kept.any():
        found, whole = cv2.connectedComponents(tissue.astype(np.uint8), connectivity=8)
        return np.asarray(whole), int(found) - 1
    nearest = np.asarray(
        ndimage.distance_transform_edt(kept == 0, return_distances=False, return_indices=True)
    )
    owner = kept[nearest[0], nearest[1]]
    relabelled = np.where(tissue, owner, 0)
    ids = np.unique(relabelled[relabelled > 0])
    lookup = np.zeros(int(relabelled.max()) + 1, dtype=np.int32)
    lookup[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return lookup[relabelled], len(ids)


def pieces_deformation(
    section: Section,
    moves: list[tuple[Any, Any]],
    *,
    note: str = "",
) -> Registration:
    """A deformation that carries each tissue piece by its own map, as a registration, not written:
    *moves* pairs a piece (a fixed image grid mask of the piece, as :func:`pieces` makes) with
    its map from fixed image grid pixels to native atlas pixels: a 2x3 matrix (the form
    ``section.transform_from`` takes), or an ``(H, W, 2)`` map on the fixed image grid (a
    registration's ``map``, a field of your own). Inside a piece its own map holds. The ground
    between is a log-Euclidean polyaffine transform (:mod:`langslice.core.geometry.polyaffine`):
    each piece's affine (an ``(H, W, 2)`` map's own least-squares affine over the piece) is
    turned along its logarithm and the ground follows the flow that blends them, so the pieces'
    affines never fold the ground between and the inverse is that flow run backwards; what an
    ``(H, W, 2)`` map adds to its affine is blended in before the flow by the same weights. A
    piece is drawn where its map carries it, past the section's linear placement too.
    DISPLACEMENT_OUTSIZED counts only what the maps add to the pieces' affines: a piece moved on
    purpose is not outsized. ``BAD_ARGUMENT`` for a map of another shape, not finite, or one
    that mirrors a piece or turns it by half a turn (a flow cannot), and for an empty piece.
    """
    from langslice.core.geometry.polyaffine import Polyaffine
    from langslice.job.registration import map_registration

    if not moves:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "give at least one (piece, map) pair")
    height, width = _shape(section)
    to_native = np.vstack([np.asarray(section.fixed_to_moving, dtype=np.float64), [0, 0, 1]])
    to_section = np.linalg.inv(to_native)
    grid = _grid_points(width, height)
    insides: list[np.ndarray] = []
    affines: list[np.ndarray] = []
    rests: list[np.ndarray | None] = []
    for piece, move in moves:
        inside = mask_weights(piece, section) >= 0.5
        held = _checked_move(move, (height, width))
        insides.append(inside)
        if held.ndim == 2:
            affines.append(to_section @ _homogeneous(held))
            rests.append(None)
            continue
        on_section = held @ to_section[:2, :2].T + to_section[:2, 2]
        affine = _fitted_affine(grid[inside], on_section[inside])
        affines.append(affine)
        undone = np.linalg.inv(affine)
        rests.append(on_section @ undone[:2, :2].T + undone[:2, 2] - grid)
    try:
        flow = Polyaffine.of(insides, affines)
    except ValueError as exc:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, str(exc)) from exc
    started = grid
    rest_inverse: np.ndarray | None = None
    if any(rest is not None for rest in rests):
        added = np.zeros_like(grid)
        for share, rest in zip(flow.weights(grid), rests, strict=True):
            if rest is not None:
                added += share[..., None] * rest
        started = grid + added
        rest_inverse = invert_px(added, -added)
    carried = flow.carry(started)
    back = flow.carry(grid, inverse=True)
    if rest_inverse is not None:
        back = back + _read_at(rest_inverse, back)
    affine_only = carried if rest_inverse is None else flow.carry(grid)
    return map_registration(
        section.reach,
        section.reach.records.get(section.id),
        carried @ to_native[:2, :2].T + to_native[:2, 2],
        note=note or "per-piece maps",
        inverse_xy=back,
        initial_xy=affine_only @ to_native[:2, :2].T + to_native[:2, 2],
    )


def _checked_move(move: Any, shape: tuple[int, int]) -> np.ndarray:
    held = np.asarray(move, dtype=np.float64)
    if held.shape not in ((2, 3), (3, 3), (*shape, 2)):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            "each map is a 2x3 matrix or an (H, W, 2) map from fixed image grid pixels to "
            f"native atlas pixels, the fixed image grid being {shape}; got {held.shape}",
        )
    if not np.isfinite(held).all():
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "a piece's map is not finite")
    return held


def _homogeneous(matrix: np.ndarray) -> np.ndarray:
    return np.vstack([matrix[:2], [0.0, 0.0, 1.0]])


def _fitted_affine(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The 3x3 least-squares affine from *source* ``(n, 2)`` to *target* points."""
    design = np.column_stack([source, np.ones(len(source))])
    solved = np.linalg.lstsq(design, target, rcond=None)[0]
    return _homogeneous(solved.T)


def _read_at(field: np.ndarray, points: np.ndarray) -> np.ndarray:
    """*field* ``(H, W, 2)`` read bilinearly at *points* ``(H, W, 2)``, its edge held past it."""
    import cv2

    return np.asarray(
        cv2.remap(
            field.astype(np.float32),
            points[..., 0].astype(np.float32),
            points[..., 1].astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ),
        dtype=np.float64,
    )


def masks_picture(
    section: Section,
    mask: Any = None,
    atlas_mask: Any = None,
    *,
    planes: AtlasPlanes | None = None,
) -> Picture:
    """The section beside its native atlas plane (*planes*, the section's own by default), each
    hatched where a fit with *mask* (a section mask on the fixed image grid) and *atlas_mask* (a
    bool array on that plane) leaves it out; not saved.
    """
    from langslice.core.sections.damage import beside

    raster = section.raster(long_edge=max(section.fixed_size))
    left = Image.fromarray(raster.array)
    if mask is not None:
        outside = mask_weights(mask, section) < 0.5
        shown = np.asarray(
            Image.fromarray((outside * 255).astype(np.uint8)).resize(
                left.size, Image.Resampling.NEAREST
            )
        )
        left = hatched(left, shown > 0)
    plane = section.plane if planes is None else planes
    template = np.asarray(plane.sample("template"), dtype=np.float32).reshape(plane.grid_shape)
    top = float(np.percentile(template, 99.5)) or 1.0
    right = Image.fromarray((np.clip(template / top, 0, 1) * 255).astype(np.uint8)).convert("RGB")
    if atlas_mask is not None:
        held = np.asarray(atlas_mask, dtype=bool)
        if held.shape != template.shape:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"an atlas mask is {template.shape} on the native plane; got {held.shape}",
            )
        right = hatched(right, ~held)
    scale = left.height / max(1, right.height)
    right = right.resize(
        (max(1, round(right.width * scale)), left.height), Image.Resampling.BILINEAR
    )
    return Picture(
        beside(left, right),
        sections=(section.id,),
        mode=PICTURE_MODE,
        caption=f"{section.id}: masks",
    )
