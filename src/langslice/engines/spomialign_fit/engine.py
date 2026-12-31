"""Fit SPOmiAlign's transforms to RoMa's matches, in LangSlice's process."""

from __future__ import annotations

import contextlib
import functools
import threading
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import cv2
import numpy as np
import numpy.typing as npt
from scipy import ndimage

from langslice.core.failures import ENGINE_FAILURES
from langslice.engines.devices import AUTO, torch_device
from langslice.engines.spomialign_fit.matching import (
    GPU_DEVICE,
    H,
    Matcher,
    W,
    load_matcher,
    ranked_matches,
)
from langslice.runtime import executor
from langslice.runtime.slots import gpu_turn, release_cached_gpu_memory, retried_on_oom

if TYPE_CHECKING:
    import torch


CORNER = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
MODES = ("rigid", "affine", "warp")
RIGID, AFFINE, WARP = MODES
INPAINT_RADIUS = 3
MIN_MATCHES = 3


@dataclass(frozen=True)
class EnginePair:
    """One section's inputs: the two canvases (``target``, the atlas image, and ``source``, the
    section, both ``(h, w, 3)`` uint8) and what may match: ``keep`` (``(h, w)`` bool, False in the
    damage zone), ``section_keep`` (False where the section mask is below one half, or None),
    ``smoothing_px`` (the field's Gaussian sigma) and ``max_shift_px`` (a match whose two ends lie
    further apart than this on the canvas is dropped; None keeps every match).
    """

    target: npt.NDArray[np.uint8]
    source: npt.NDArray[np.uint8]
    keep: npt.NDArray[np.bool_]
    smoothing_px: float
    section_keep: npt.NDArray[np.bool_] | None = None
    max_shift_px: float | None = None


@dataclass(frozen=True)
class EngineAnswer:
    """What the engine fitted for one section: ``matrix`` (2 x 3, source canvas px to target canvas
    px; the linear part, the identity for ``warp``), ``residual`` (h x w x 2, the warp mode: the
    full map minus the linear part), ``pairs`` fitted and ``error`` (why it failed, empty if it did
    not).
    """

    pairs: int = 0
    matrix: npt.NDArray[np.float64] | None = None
    residual: npt.NDArray[np.float32] | None = None
    error: str = ""


_MATCHING = threading.Lock()
"""Held while this process matches a pair: one on the device at a time, so sections fitted together
on threads take one pair's GPU memory and one slot of the GPU queue."""


@contextlib.contextmanager
def _matcher(device: torch.device) -> Generator[Matcher, None, None]:
    """The matcher on *device*, alone and in the machine's GPU queue; it is kept loaded between
    calls."""
    build = functools.partial(load_matcher, device)
    on_gpu = device.type == GPU_DEVICE
    with _MATCHING, gpu_turn(str(device)):
        try:
            yield retried_on_oom(lambda: executor.kept(("roma", str(device)), build), gpu=on_gpu)[0]
        finally:
            if on_gpu:
                release_cached_gpu_memory()


def load(device_name: str = AUTO) -> None:
    """Load the matcher on the torch *device_name*, downloading its weights on first use, so that
    what keeps every section from being matched is raised once, before the first."""
    with _matcher(torch_device(device_name)):
        pass


def match_pair(
    pair: EnginePair, *, top_k: int, device_name: str = AUTO
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Match one section's pair: the *top_k* most confident matches :func:`choose_pairs` keeps, as
    their atlas ends, their section ends (each ``(n, 2)`` px of the grid, corner based) and their
    certainty ``(n,)``, most confident first.

    Only the matching holds the device and the machine's GPU queue.
    """
    device = torch_device(device_name)
    with _matcher(device) as model:
        match = functools.partial(ranked_matches, model, device, pair.target, pair.source)
        (atlas_grid, section_grid, certainty), _ = retried_on_oom(
            match, gpu=device.type == GPU_DEVICE
        )
    kept = choose_pairs(pair, atlas_grid, section_grid, grid_maps(pair)[1], top_k=top_k)
    return atlas_grid[kept], section_grid[kept], certainty[kept]


def fit_pair(pair: EnginePair, *, mode: str, top_k: int, device_name: str = AUTO) -> EngineAnswer:
    """Match one section's pair (:func:`match_pair`) and fit the transform *mode* (``rigid``,
    ``affine`` or ``warp``) names, from the *top_k* most confident matches. A failure is the
    answer's error.

    The fit on the matches is CPU work, so another thread's section is matched meanwhile.
    """
    try:
        atlas_grid, section_grid, _ = match_pair(pair, top_k=top_k, device_name=device_name)
        return fit_matches(pair, atlas_grid, section_grid, mode=mode, top_k=top_k)
    except ENGINE_FAILURES as error:
        return EngineAnswer(error=f"{type(error).__name__}: {error}")


def grid_maps(pair: EnginePair) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The 3 x 3 maps between the pair's canvas px and the matcher's grid px (corner based): canvas
    to grid, and grid to canvas."""
    h, w = cast("tuple[int, int]", pair.target.shape[:2])
    to_grid = CORNER @ resize_map((w, h), (W, H))
    return to_grid, np.linalg.inv(resize_map((w, h), (W, H))) @ np.linalg.inv(CORNER)


def fit_matches(
    pair: EnginePair,
    atlas_grid: npt.NDArray[np.float64],
    section_grid: npt.NDArray[np.float64],
    *,
    mode: str,
    top_k: int,
) -> EngineAnswer:
    """Fit the transform *mode* names to one pair's matches, most confident first (each end
    ``(n, 2)`` px of the grid, as :func:`match_pair` gives them, from RoMa or from anywhere)."""
    h, w = cast("tuple[int, int]", pair.target.shape[:2])
    to_grid, from_grid = grid_maps(pair)
    fitted = choose_pairs(pair, atlas_grid, section_grid, from_grid, top_k=top_k)
    if len(fitted) < MIN_MATCHES:
        return EngineAnswer(
            error=f"only {len(fitted)} matches outside the marked damage and the shift limit"
        )

    atlas_grid = atlas_grid[fitted]
    section_grid = section_grid[fitted]
    linear_raw = linear_fit(atlas_grid, section_grid, mode)
    matrix = (from_grid @ homogeneous(linear_raw) @ to_grid)[:2]
    if mode in (RIGID, AFFINE):
        return EngineAnswer(pairs=len(fitted), matrix=matrix)

    ones = np.ones((len(section_grid), 1))
    moved = (linear_raw @ np.hstack([section_grid, ones]).T).T
    displacement = smoothed_field(moved, atlas_grid, pair.smoothing_px)
    affine_raw = homogeneous(linear_raw) @ to_grid
    residual = field_on_canvas(displacement, affine_raw, from_grid, matrix, (w, h))
    return EngineAnswer(pairs=len(fitted), matrix=matrix, residual=residual)


def resize_map(size_from: tuple[int, int], size_to: tuple[int, int]) -> npt.NDArray[np.float64]:
    """The homogeneous 3 x 3 map from the first image's px to the second's through a plain resize
    between two ``(width, height)`` sizes.
    """
    sx, sy = size_to[0] / size_from[0], size_to[1] / size_from[1]
    return np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])


def homogeneous(matrix: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Extend a 2 x 3 (or 3 x 3) affine to its 3 x 3 homogeneous form."""
    rows = np.asarray(matrix, np.float64)[:2]
    return np.vstack([rows, [0.0, 0.0, 1.0]])


def choose_pairs(
    pair: EnginePair,
    atlas_grid: npt.NDArray[np.float64],
    section_grid: npt.NDArray[np.float64],
    from_grid: npt.NDArray[np.float64],
    *,
    top_k: int,
) -> npt.NDArray[np.intp]:
    """Drop the matches in the damage zone, off the mask or whose ends lie further apart than
    ``max_shift_px``, then take top_k."""
    h, w = cast("tuple[int, int]", pair.keep.shape)
    atlas_at = atlas_grid @ from_grid[:2, :2].T + from_grid[:2, 2]
    section_at = section_grid @ from_grid[:2, :2].T + from_grid[:2, 2]
    kept = pair.keep[_rows(atlas_at, h), _cols(atlas_at, w)]
    if pair.section_keep is not None:
        kept &= pair.section_keep[_rows(section_at, h), _cols(section_at, w)]
    if pair.max_shift_px is not None:
        kept &= np.linalg.norm(section_at - atlas_at, axis=1) <= pair.max_shift_px
    return np.flatnonzero(kept)[:top_k]


def _rows(points: npt.NDArray[np.float64], h: int) -> npt.NDArray[np.intp]:
    return np.clip(np.rint(points[:, 1]).astype(int), 0, h - 1)


def _cols(points: npt.NDArray[np.float64], w: int) -> npt.NDArray[np.intp]:
    return np.clip(np.rint(points[:, 0]).astype(int), 0, w - 1)


def linear_fit(
    atlas_grid: npt.NDArray[np.float64],
    section_grid: npt.NDArray[np.float64],
    mode: str,
) -> npt.NDArray[np.float64]:
    """Fit the linear part *mode* names, section to atlas, on the grid."""
    if mode == RIGID:
        return rigid_fit(atlas_grid, section_grid)
    if mode == WARP:
        return np.eye(3)[:2]
    ones = np.ones((len(section_grid), 1))
    design = np.hstack([section_grid, ones])
    solution = np.linalg.lstsq(design, atlas_grid, rcond=None)[0]
    return np.asarray(solution, np.float64).T


def rigid_fit(
    fixed: npt.NDArray[np.float64], moving: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Fit the rotation and shift that best take *moving* onto *fixed*."""
    fixed_centre = cast("npt.NDArray[np.float64]", fixed.mean(axis=0))
    moving_centre = cast("npt.NDArray[np.float64]", moving.mean(axis=0))
    covariance = (moving - moving_centre).T @ (fixed - fixed_centre)
    u, _, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T
    shift = fixed_centre - rotation @ moving_centre
    matrix = np.hstack([rotation, shift.reshape(2, 1)]).astype(np.float32)
    return matrix.astype(np.float64)


def smoothed_field(
    fixed: npt.NDArray[np.float64],
    moving: npt.NDArray[np.float64],
    smoothing_px: float,
) -> npt.NDArray[np.float64]:
    """Make SPOmiAlign's smoothed match field on the grid: each pair's displacement, filled in
    between the pairs and blurred. The fill is held to the range the pairs span: TELEA inpainting
    carries gradients on, and across a wide gap or past the outermost pairs it runs past every
    pair's value."""
    means: dict[tuple[int, int], tuple[float, float, int]] = {}
    moving_rows = cast("list[list[float]]", moving.tolist())
    fixed_rows = cast("list[list[float]]", fixed.tolist())
    for (mx, my), (fx, fy) in zip(moving_rows, fixed_rows, strict=True):
        x, y = round(fx), round(fy)
        if not (0 <= x < W and 0 <= y < H):
            continue
        ddx, ddy = mx - fx, my - fy
        previous = means.get((y, x))
        n = 0
        if previous is not None:
            mean_x, mean_y, n = previous
            ddx = (mean_x * n + ddx) / (n + 1)
            ddy = (mean_y * n + ddy) / (n + 1)
        means[(y, x)] = (float(np.float32(ddx)), float(np.float32(ddy)), n + 1)
    if not means:
        return np.zeros((H, W, 2))

    dx = np.zeros((H, W), dtype=np.float32)
    dy = np.zeros((H, W), dtype=np.float32)
    known = np.zeros((H, W), dtype=bool)
    rows = [y for y, _ in means]
    cols = [x for _, x in means]
    dx[rows, cols] = [mean[0] for mean in means.values()]
    dy[rows, cols] = [mean[1] for mean in means.values()]
    known[rows, cols] = True

    unknown = (~known).astype(np.uint8) * 255
    size = int(max(3, (smoothing_px * 6) // 2 * 2 + 1))
    channels: list[npt.NDArray[np.float32]] = []
    for start in (dx, dy):
        matched = start[known]
        filled = np.clip(
            cv2.inpaint(start, unknown, INPAINT_RADIUS, cv2.INPAINT_TELEA),
            matched.min(),
            matched.max(),
        )
        blurred = cv2.GaussianBlur(filled, (size, size), smoothing_px)
        channels.append(np.asarray(blurred, dtype=np.float32))
    return np.stack(channels, axis=-1).astype(np.float64)


def field_on_canvas(
    displacement: npt.NDArray[np.float64],
    affine_raw: npt.NDArray[np.float64],
    from_grid: npt.NDArray[np.float64],
    matrix: npt.NDArray[np.float64],
    size: tuple[int, int],
) -> npt.NDArray[np.float32]:
    """Read the grid's field at every canvas pixel, less the linear part."""
    w, h = size
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    canvas = np.column_stack((xs.ravel(), ys.ravel())).astype(np.float64)
    linear = canvas @ matrix[:, :2].T + matrix[:, 2]
    full = _read_field(displacement, affine_raw, from_grid, canvas)
    return (full - linear).reshape(h, w, 2).astype(np.float32)


def _read_field(
    displacement: npt.NDArray[np.float64],
    affine_raw: npt.NDArray[np.float64],
    from_grid: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Map canvas points through the linear part and the field, as ITK does."""
    grid = points @ affine_raw[:2, :2].T + affine_raw[:2, 2]
    inside = (
        (grid[:, 0] >= -0.5)
        & (grid[:, 0] <= W - 0.5)
        & (grid[:, 1] >= -0.5)
        & (grid[:, 1] <= H - 0.5)
    )
    moved = grid.copy()
    map_coordinates = cast("Callable[..., npt.NDArray[np.float64]]", ndimage.map_coordinates)
    for c in range(2):
        sampled = map_coordinates(
            displacement[..., c],
            [grid[:, 1], grid[:, 0]],
            order=1,
            mode="nearest",
        )
        moved[:, c] += np.where(inside, sampled, 0.0)
    return moved @ from_grid[:2, :2].T + from_grid[:2, 2]
