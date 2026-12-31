"""Match a section and its atlas plane with RoMa and fit SPOmiAlign's transforms to the
matches, in the process that runs it (the engine service, or the caller's)."""

from __future__ import annotations

import contextlib
import functools
import importlib
import threading
import warnings
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image
from scipy import ndimage

from langslice.core.failures import ENGINE_FAILURES
from langslice.engines.registration import AUTO, GPU, resolve_device
from langslice.runtime import executor
from langslice.runtime.slots import (
    gpu_turn,
    making_fft_plans,
    release_cached_gpu_memory,
    retried_on_oom,
)

if TYPE_CHECKING:
    import torch

Floats = npt.NDArray[np.float64]
Mode = Literal["rigid", "affine", "warp"]

H, W = 864, 1152
"""The matcher's grid, rows by columns."""
COARSE_RES = 560
CORNER = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
INPAINT_RADIUS = 3
MIN_MATCHES = 3
WEIGHTS = {
    "roma_outdoor.pth": "https://github.com/Parskatt/storage/releases/"
    "download/roma/roma_outdoor.pth",
    "dinov2_vitl14_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/"
    "dinov2_vitl14/dinov2_vitl14_pretrain.pth",
}


@dataclass(frozen=True)
class Edges:
    """How SPOmiAlign weighs a match by the section's edges: the luminance band-passed between
    *sigma* and *decay* (shares of the short side) and raised to *power*, binarised by Otsu; a
    match off an edge weighs *off_edge*, and only the best of each *nms_kernel* window counts."""

    sigma: float = 2.0
    decay: float = 5.0
    power: float = 1.2
    off_edge: float = 0.1
    nms_kernel: int = 3
    nms_floor: float = 1e-6


EDGES = Edges()


class Matcher(Protocol):
    """RoMa's dense matcher: ``match(atlas, section, device=)`` gives ``(warp, certainty)``."""

    def match(
        self, atlas: Image.Image, section: Image.Image, /, *, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass(frozen=True)
class EnginePair:
    """One section's two canvases, ``target`` (the atlas) and ``source`` (the section), ``(h, w,
    3)`` uint8, and what may match: ``keep`` False in the damage zone, ``section_keep`` False
    off the section mask (None: no mask), matches whose ends lie more than ``max_shift_px``
    apart dropped (None: none); ``smoothing_px`` the warp's Gaussian sigma."""

    target: npt.NDArray[np.uint8]
    source: npt.NDArray[np.uint8]
    keep: npt.NDArray[np.bool_]
    smoothing_px: float
    section_keep: npt.NDArray[np.bool_] | None = None
    max_shift_px: float | None = None


@dataclass(frozen=True)
class LinearFit:
    """A rigid or affine *matrix* (2 x 3, source canvas px to target canvas px) from *pairs*."""

    pairs: int
    matrix: Floats


@dataclass(frozen=True)
class WarpFit:
    """A warp: *matrix* (2 x 3) and *residual* (h x w x 2, the full map less it) from *pairs*."""

    pairs: int
    matrix: Floats
    residual: npt.NDArray[np.float32]


@dataclass(frozen=True)
class NoFit:
    """Why a section could not be fitted."""

    error: str


EngineAnswer = LinearFit | WarpFit | NoFit

_MATCHING = threading.Lock()
"""One pair matched at a time in a process: one pair's GPU memory and one GPU slot."""


def weights_missing() -> list[str]:
    """The RoMa weight files (keys of :data:`WEIGHTS`) missing from torch's hub cache."""
    import torch

    checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
    return [name for name in WEIGHTS if not (checkpoints / name).exists()]


def load_matcher(device: torch.device) -> Matcher:
    """RoMa outdoor as SPOmiAlign builds it, its weights fetched to torch's hub on first use."""
    roma_outdoor: Callable[..., Matcher] = importlib.import_module("romatch").roma_outdoor
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Local correlation is not supported")
        return roma_outdoor(
            device=device, coarse_res=COARSE_RES, upsample_res=(H, W), use_custom_corr=False
        )


def torch_device(option: str) -> torch.device:
    """The ``torch.device`` of a device option; ``RuntimeError`` for one torch does not see."""
    import torch

    device = torch.device(resolve_device(option))
    if device.type == GPU and not (
        torch.cuda.is_available() and (device.index or 0) < torch.cuda.device_count()
    ):
        raise RuntimeError(f"Requested device {option!r} is not available")
    return device


@contextlib.contextmanager
def _matcher(device: torch.device) -> Generator[Matcher, None, None]:
    """The matcher on *device*, kept loaded between calls, alone and in the GPU queue."""
    build = functools.partial(load_matcher, device)
    on_gpu = device.type == GPU
    with _MATCHING, gpu_turn(str(device)):
        try:
            yield retried_on_oom(lambda: executor.kept(("roma", str(device)), build), gpu=on_gpu)[0]
        finally:
            if on_gpu:
                release_cached_gpu_memory()


def load(device_name: str = AUTO) -> None:
    """Load the matcher, downloading its weights on first use, so a failure is raised once."""
    with _matcher(torch_device(device_name)):
        pass


def edge_weight(section: Image.Image, device: torch.device) -> torch.Tensor:
    """The section's edges on the grid as SPOmiAlign weights matches, 1 on an edge else 0."""
    import torch

    rgb = (torch.tensor(np.asarray(section.resize((W, H)))) / 255.0).permute(2, 0, 1)
    grey = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]).to(device)
    rows, cols = torch.meshgrid(
        torch.arange(H, device=device) - H // 2,
        torch.arange(W, device=device) - W // 2,
        indexing="ij",
    )
    distance_sq = cols**2 + rows**2
    short = min(H, W)
    sigma = EDGES.sigma * short / 100.0
    high_pass = 1.0 - torch.exp(-distance_sq / (2 * (sigma**2) + 1e-6))
    low_pass = torch.exp(-torch.sqrt(distance_sq) / (EDGES.decay * short + 1e-6))
    fft: Any = torch.fft
    with making_fft_plans(device):
        spectrum = fft.fftshift(fft.fft2(grey[None, None]))
        filtered: torch.Tensor = fft.ifft2(fft.ifftshift(spectrum * high_pass * low_pass)).real
    edges = torch.abs(filtered.squeeze())
    edges = (edges - edges.min()) / (edges.max() - edges.min() + 1e-8)
    levels = (torch.pow(edges, EDGES.power).cpu().numpy() * 255).astype(np.uint8)
    _, binary = cv2.threshold(levels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return torch.from_numpy(binary).float().to(device) / 255.0


def ranked_matches(
    model: Matcher,
    device: torch.device,
    target: npt.NDArray[np.uint8],
    source: npt.NDArray[np.uint8],
) -> tuple[Floats, Floats, Floats]:
    """Every match of the pair, most confident first by its edge-weighted certainty (0 where a
    stronger one lies in its window): the atlas ends and the section ends ``(n, 2)`` in grid px
    (corner based), and that certainty. RoMa's feature maps print at their shortest, which takes
    an eighth off a pair's time."""
    import torch

    printoptions: Any = importlib.import_module("torch._tensor_str").printoptions
    section = Image.fromarray(source).convert("RGB")
    with printoptions(edgeitems=1):
        warp, certainty = model.match(
            Image.fromarray(target).convert("RGB"), section, device=device
        )
    edge = edge_weight(section, device)
    certainty = certainty.squeeze(0) if certainty.dim() == 3 else certainty
    edge_both = torch.cat((torch.zeros_like(edge), edge), dim=1)
    weighted = certainty * (edge_both * (1.0 - EDGES.off_edge) + EDGES.off_edge)
    weighted[:, :W] = 0
    batch = weighted[None, None]
    kernel = EDGES.nms_kernel
    window = torch.nn.functional.max_pool2d(batch, kernel, stride=1, padding=kernel // 2)
    suppressed = (batch * ((batch == window) & (batch > EDGES.nms_floor))).squeeze()
    ranked, order = torch.sort(suppressed.reshape(-1), descending=True)
    ends = warp.reshape(-1, 4)[order]
    scale = torch.tensor([W / 2, H / 2], device=ends.device)
    atlas_grid = (ends[:, :2] + 1) * scale
    section_grid = (ends[:, 2:] + 1) * scale
    return (
        atlas_grid.cpu().numpy().astype(np.float64),
        section_grid.cpu().numpy().astype(np.float64),
        ranked.cpu().numpy().astype(np.float64),
    )


def resize_map(size_from: tuple[int, int], size_to: tuple[int, int]) -> Floats:
    """The 3 x 3 map between the px of two ``(width, height)`` sizes under a plain resize."""
    sx, sy = size_to[0] / size_from[0], size_to[1] / size_from[1]
    return np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])


def homogeneous(matrix: npt.ArrayLike) -> Floats:
    """A 2 x 3 (or 3 x 3) affine as 3 x 3."""
    return np.vstack([np.asarray(matrix, np.float64)[:2], [0.0, 0.0, 1.0]])


def choose_pairs(
    pair: EnginePair, atlas_grid: Floats, section_grid: Floats, from_grid: Floats, *, top_k: int
) -> npt.NDArray[np.intp]:
    """The *top_k* first matches outside the damage zone, on the mask and within the shift."""
    h, w = pair.keep.shape[:2]

    def at(points: Floats) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        return (
            np.clip(np.rint(points[:, 1]).astype(np.intp), 0, h - 1),
            np.clip(np.rint(points[:, 0]).astype(np.intp), 0, w - 1),
        )

    atlas_at = atlas_grid @ from_grid[:2, :2].T + from_grid[:2, 2]
    section_at = section_grid @ from_grid[:2, :2].T + from_grid[:2, 2]
    kept = pair.keep[at(atlas_at)]
    if pair.section_keep is not None:
        kept &= pair.section_keep[at(section_at)]
    if pair.max_shift_px is not None:
        kept &= np.linalg.norm(section_at - atlas_at, axis=1) <= pair.max_shift_px
    return np.flatnonzero(kept)[:top_k]


def linear_fit(atlas_grid: Floats, section_grid: Floats, mode: Mode) -> Floats:
    """The linear part *mode* names, section to atlas on the grid (a warp's is the identity)."""
    if mode == "warp":
        return np.eye(3)[:2]
    if mode == "affine":
        design = np.hstack([section_grid, np.ones((len(section_grid), 1))])
        return np.asarray(np.linalg.lstsq(design, atlas_grid, rcond=None)[0], np.float64).T
    atlas_centre = np.asarray(atlas_grid.mean(axis=0), np.float64)
    section_centre = np.asarray(section_grid.mean(axis=0), np.float64)
    u, _, vt = np.linalg.svd((section_grid - section_centre).T @ (atlas_grid - atlas_centre))
    if np.linalg.det(vt.T @ u.T) < 0:
        vt[-1, :] *= -1
    rotation = vt.T @ u.T
    shift = atlas_centre - rotation @ section_centre
    return np.hstack([rotation, shift.reshape(2, 1)]).astype(np.float32).astype(np.float64)


def smoothed_field(fixed: Floats, moving: Floats, smoothing_px: float) -> Floats:
    """SPOmiAlign's match field on the grid: each pixel's mean displacement, filled in between
    the matches (TELEA, held to the range the matches span, which it overshoots across a gap)
    and blurred."""
    x, y = np.rint(fixed[:, 0]), np.rint(fixed[:, 1])
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    if not inside.any():
        return np.zeros((H, W, 2))
    flat = (y[inside] * W + x[inside]).astype(np.intp)
    counts = np.bincount(flat, minlength=H * W).reshape(H, W)
    known = counts > 0
    unknown = (~known).astype(np.uint8) * 255
    size = int(max(3, (smoothing_px * 6) // 2 * 2 + 1))
    channels: list[npt.NDArray[np.float32]] = []
    for axis in range(2):
        sums = np.bincount(flat, (moving - fixed)[inside, axis], minlength=H * W).reshape(H, W)
        start = np.where(known, sums / np.maximum(counts, 1), 0.0).astype(np.float32)
        matched = start[known]
        filled = np.clip(
            cv2.inpaint(start, unknown, INPAINT_RADIUS, cv2.INPAINT_TELEA),
            matched.min(),
            matched.max(),
        )
        blurred = cv2.GaussianBlur(filled, (size, size), smoothing_px)
        channels.append(np.asarray(blurred, np.float32))
    return np.stack(channels, axis=-1).astype(np.float64)


def _residual(
    displacement: Floats,
    affine_raw: Floats,
    from_grid: Floats,
    matrix: Floats,
    size: tuple[int, int],
) -> npt.NDArray[np.float32]:
    """The grid's field at every canvas pixel through the linear part, less *matrix*."""
    w, h = size
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    canvas = np.column_stack((xs.ravel(), ys.ravel())).astype(np.float64)
    grid = canvas @ affine_raw[:2, :2].T + affine_raw[:2, 2]
    inside = (grid[:, 0] >= -0.5) & (grid[:, 0] <= W - 0.5)
    inside &= (grid[:, 1] >= -0.5) & (grid[:, 1] <= H - 0.5)
    moved = grid.copy()
    for c in range(2):
        sampled = np.asarray(
            ndimage.map_coordinates(
                displacement[..., c], [grid[:, 1], grid[:, 0]], order=1, mode="nearest"
            ),
            np.float64,
        )
        moved[:, c] += np.where(inside, sampled, 0.0)
    full = moved @ from_grid[:2, :2].T + from_grid[:2, 2]
    linear = canvas @ matrix[:, :2].T + matrix[:, 2]
    return (full - linear).reshape(h, w, 2).astype(np.float32)


def fitted(
    pair: EnginePair, atlas_grid: Floats, section_grid: Floats, *, mode: Mode, top_k: int
) -> EngineAnswer:
    """What *mode* names fitted to one pair's matches, most confident first (grid px)."""
    h, w = pair.target.shape[:2]
    grid_map = resize_map((w, h), (W, H))
    to_grid, from_grid = CORNER @ grid_map, np.linalg.inv(grid_map) @ np.linalg.inv(CORNER)
    chosen = choose_pairs(pair, atlas_grid, section_grid, from_grid, top_k=top_k)
    if len(chosen) < MIN_MATCHES:
        return NoFit(f"only {len(chosen)} matches outside the marked damage and the shift limit")
    atlas_grid, section_grid = atlas_grid[chosen], section_grid[chosen]
    linear_raw = linear_fit(atlas_grid, section_grid, mode)
    matrix = (from_grid @ homogeneous(linear_raw) @ to_grid)[:2]
    if mode != "warp":
        return LinearFit(len(chosen), matrix)
    moved = section_grid @ linear_raw[:, :2].T + linear_raw[:, 2]
    field = smoothed_field(moved, atlas_grid, pair.smoothing_px)
    affine_raw = homogeneous(linear_raw) @ to_grid
    return WarpFit(len(chosen), matrix, _residual(field, affine_raw, from_grid, matrix, (w, h)))


def fit_pair(pair: EnginePair, *, mode: Mode, top_k: int, device_name: str = AUTO) -> EngineAnswer:
    """Match one pair with RoMa and fit *mode* to its *top_k* best kept matches, or a ``NoFit``."""
    try:
        device = torch_device(device_name)
        with _matcher(device) as model:
            match = functools.partial(ranked_matches, model, device, pair.target, pair.source)
            (atlas_grid, section_grid, _), _ = retried_on_oom(match, gpu=device.type == GPU)
        return fitted(pair, atlas_grid, section_grid, mode=mode, top_k=top_k)
    except ENGINE_FAILURES as error:
        return NoFit(f"{type(error).__name__}: {error}")
