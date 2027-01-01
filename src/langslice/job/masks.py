"""What a fit compares, on both sides, as plain arrays: a section mask is a bool or 0..1
``(rows, cols)`` array on the section's fixed image grid, an atlas mask a bool array on a
native atlas plane (``planes.mask(regions)`` gives regions there). These functions make the
ones LangSlice knows how to make (regions, marked damage, tissue pieces) and widen, soften and
resample them; numpy, scipy and OpenCV do the rest."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from langslice.core.atlas.regions import RegionSet
from langslice.core.geometry.affine import affine_grid
from langslice.core.geometry.inversion import invert_px
from langslice.core.refusal import RefusedError
from langslice.core.sections.mask_shapes import disk, grown

if TYPE_CHECKING:
    from langslice.core.atlas.planes import AtlasPlanes
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace
    from langslice.job.registration import Registration
    from langslice.job.section import Section

DAMAGE_MARGIN_MM = 0.1
"""The margin around marked damage the damage-aware fits leave out, mm at mouse size."""
PIECE_LEAST_PX = 3
"""The fewest pixels a piece holds: an affine needs three points."""


def _shape(section: Section) -> tuple[int, int]:
    width, height = section.fixed_size
    return int(height), int(width)


def mask_weights(mask: npt.ArrayLike, section: Section) -> np.ndarray:
    """*mask* (a bool or 0..1 ``(rows, cols)`` array on *section*'s fixed image grid) as float32
    weights in 0..1; refused for anything else."""
    try:
        values = np.asarray(mask, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise RefusedError(
            "a section mask is a (rows, cols) array on the section's fixed image grid; "
            f"got {type(mask).__name__}",
        ) from exc
    if values.ndim != 2:
        raise RefusedError("a mask array is (rows, cols)")
    if values.shape != _shape(section):
        raise RefusedError(
            f"a fixed image grid mask is {_shape(section)}; got {values.shape}",
        )
    return np.clip(np.nan_to_num(values), 0.0, 1.0)


def marked_on_plane(
    state: Stack, workspace: Workspace, record: SectionRecord, planes: AtlasPlanes
) -> np.ndarray | None:
    """The damage marked on *record*, bool on the native plane *planes*; None while nothing is
    marked. A picture's half (``shown_left``...) is read through the section's placement now, as
    the damage picture and ``shown_as`` read it, so a turned or mirrored section loses the half
    its picture shows."""
    from langslice.core.atlas.planes import ANNOTATION
    from langslice.core.maps.section_maps import section_frame
    from langslice.core.sections.damage import marked_entries

    marked = marked_entries(record)
    if not marked:
        return None
    lost = RegionSet.of(workspace.atlas, marked)
    placed = record.model_copy(update={"deformation": None})
    frame = section_frame(state, workspace, placed)
    to_fit = frame.placement.plane_to_pixels(frame.spacing_mm)
    labels = np.asarray(planes.sample(ANNOTATION, order=0)).reshape(planes.grid_shape)
    return np.asarray(lost.mask(labels, lost.sides_on(planes, to_fit)), dtype=bool)


def damage_mask(
    section: Section, planes: AtlasPlanes | None = None, *, margin_um: float = 0.0
) -> np.ndarray:
    """Bool ``(rows, cols)`` on the native atlas plane *planes* (the section's own by default):
    the damage marked on *section*, its sides applied, widened by *margin_um*. LangSlice's
    fits leave out ``damage_mask(s, margin_um=damage_margin_um(s))``."""
    held = section.plane if planes is None else planes
    run = section.reach.run
    record = section.reach.record(section.id)
    try:
        marked = marked_on_plane(run.state, run.workspace, record, held)
    except ValueError as exc:
        raise RefusedError(f"{record.id}: {exc}") from exc
    if marked is None:
        return np.zeros(tuple(int(n) for n in held.grid_shape), dtype=bool)
    if margin_um <= 0 or not marked.any():
        return marked
    return dilate(marked, margin_um, um_per_px=float(min(held.px_um)))


def damage_margin_um(section: Section) -> float:
    """The margin LangSlice's fits leave around marked damage, um at the atlas's brain size."""
    from langslice.core.atlas.atlas import brain_scale

    return round(
        float(DAMAGE_MARGIN_MM * brain_scale(section.reach.run.workspace.atlas)) * 1000.0, 1
    )


def dilate(mask: npt.ArrayLike, um: float, *, um_per_px: float) -> np.ndarray:
    """*mask* (``(rows, cols)``) widened by *um* micrometres at *um_per_px* (negative erodes);
    a bool mask comes back bool, weights as float32 weights."""
    held = np.asarray(mask)
    widened = grown(held, float(um) / float(um_per_px))
    return widened >= 0.5 if held.dtype == bool else widened


def pieces(
    section: Section,
    tissue: npt.ArrayLike,
    *,
    min_area_mm2: float = 0.5,
    split_um: float = 0.0,
) -> list[np.ndarray]:
    """The connected parts of *tissue* (a fixed image grid mask) of at least *min_area_mm2*,
    largest first, each a bool mask. *split_um* above 0 also splits pieces joined by a bridge
    narrower than twice it (eroded by a disc of that radius, each pixel to the nearest part)."""
    import cv2

    inside = mask_weights(tissue, section) >= 0.5
    px_mm2 = (section.spacing_mm) ** 2
    if split_um > 0:
        labels, count = _split_pieces(
            inside, split_um / (section.spacing_mm * 1000.0), min_area_mm2 / px_mm2
        )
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
    moves: list[tuple[npt.ArrayLike, npt.ArrayLike]],
    *,
    note: str = "",
) -> Registration:
    """A deformation carrying each piece (a fixed image grid mask, as :func:`pieces` makes) by
    its own map (2x3, or ``(H, W, 2)`` on the fixed image grid), not written. The ground between
    is a log-Euclidean polyaffine flow of the pieces' affines, which never folds; a map's own
    residual over its affine is blended in first. Refused for a map that mirrors or half-turns a
    piece, or an empty piece."""
    from langslice.core.geometry.polyaffine import Polyaffine
    from langslice.job.registration import map_registration

    if not moves:
        raise RefusedError("give at least one (piece, map) pair")
    height, width = _shape(section)
    to_native = np.vstack([np.asarray(section.fixed_to_moving, dtype=np.float64), [0, 0, 1]])
    to_section = np.linalg.inv(to_native)
    grid = affine_grid(np.eye(3), (width, height))
    insides: list[np.ndarray] = []
    affines: list[np.ndarray] = []
    rests: list[np.ndarray | None] = []
    for number, (piece, move) in enumerate(moves):
        inside = _piece_inside(piece, number, section)
        held = _checked_move(move, (height, width))
        insides.append(inside)
        if held.ndim == 2:
            affines.append(to_section @ _homogeneous(held))
            rests.append(None)
            continue
        on_section = held @ to_section[:2, :2].T + to_section[:2, 2]
        affine = _fitted_affine(grid[inside], on_section[inside])
        try:
            undone = np.linalg.inv(affine)
        except np.linalg.LinAlgError as exc:
            raise RefusedError(
                f"piece {number}'s map flattens it to a line or a point: no affine fits it"
            ) from exc
        affines.append(affine)
        rests.append(on_section @ undone[:2, :2].T + undone[:2, 2] - grid)
    try:
        flow = Polyaffine.of(insides, affines)
    except ValueError as exc:
        raise RefusedError(str(exc)) from exc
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
        back += _read_at(rest_inverse, back)
    affine_only = carried if rest_inverse is None else flow.carry(grid)
    return map_registration(
        section.reach,
        section.reach.record(section.id),
        carried @ to_native[:2, :2].T + to_native[:2, 2],
        note=note or "per-piece maps",
        inverse_xy=back,
        initial_xy=affine_only @ to_native[:2, :2].T + to_native[:2, 2],
    )


def _piece_inside(piece: npt.ArrayLike, number: int, section: Section) -> np.ndarray:
    inside = mask_weights(piece, section) >= 0.5
    count = int(np.count_nonzero(inside))
    if count < PIECE_LEAST_PX:
        raise RefusedError(
            f"piece {number} holds {count or 'no'} pixels at 0.5 or more: a piece is a fixed "
            f"image grid mask of at least {PIECE_LEAST_PX} pixels"
        )
    return inside


def _checked_move(move: npt.ArrayLike, shape: tuple[int, int]) -> np.ndarray:
    try:
        held = np.asarray(move, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RefusedError(
            "each map is a 2x3 matrix or an (H, W, 2) map, not a "
            f"{type(move).__name__}: a registration's .matrix or .map gives one"
        ) from exc
    if held.shape not in ((2, 3), (3, 3), (*shape, 2)):
        raise RefusedError(
            "each map is a 2x3 matrix or an (H, W, 2) map from fixed image grid pixels to "
            f"native atlas pixels, the fixed image grid being {shape}; got {held.shape}",
        )
    if not np.isfinite(held).all():
        raise RefusedError("a piece's map is not finite")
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
