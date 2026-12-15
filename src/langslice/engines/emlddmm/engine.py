"""Run emlddmm's stack fit on LangSlice's own LDDMM, for ``langslice.engines.emlddmm``."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform, Transform
from langslice.engines.atlas_average import averaged_image
from langslice.engines.devices import on_gpu, resolve_device
from langslice.engines.lddmm.stack import SliceAffineTransform, StackLDDMMRegistration
from langslice.engines.sorting import Sorting

GB = 1e9
Mode = Literal["stack", "plane"]
Array = np.ndarray


@dataclass(frozen=True)
class Schedule:
    """emlddmm's keyword arguments per scale (coarse, middle, fine): ``iterations`` steps, the
    velocity kernel ``kernel_um`` (``a``) and ``velocity_size_um`` (``dv``), ``warp_start``
    (``v_start``; past the steps leaves the warp off), the descent steps ``warp_step`` (``ev``),
    ``affine_step`` (``eA``) and ``slice_step`` (``eA2d``), ``warp_sigma`` (``sigmaR``), how much
    each scale downsamples (``down_atlas``, ``down_stack``, per axis) and ``local_contrast`` (the
    contrast fit's block, pixels per axis).
    """

    iterations: tuple[int, ...]
    kernel_um: float
    velocity_size_um: float
    warp_start: int
    warp_step: float
    affine_step: float
    slice_step: float
    warp_sigma: float
    down_atlas: tuple[tuple[int, int, int], ...] = ((4, 4, 4), (2, 2, 2), (1, 1, 1))
    down_stack: tuple[tuple[int, int, int], ...] = ((1, 4, 4), (1, 2, 2), (1, 1, 1))
    local_contrast: tuple[int, int, int] = (1, 16, 16)

    def keywords(self) -> dict[str, list[object]]:
        """Return the schedule under emlddmm's keyword names, lists as its example config."""
        return {
            "downI": [list(scale) for scale in self.down_atlas],
            "downJ": [list(scale) for scale in self.down_stack],
            "n_iter": [int(steps) for steps in self.iterations],
            "a": [float(self.kernel_um)],
            "dv": [self.velocity_size_um],
            "v_start": [self.warp_start],
            "ev": [self.warp_step],
            "eA": [self.affine_step],
            "eA2d": [self.slice_step],
            "local_contrast": [list(self.local_contrast)],
            "sigmaR": [float(self.warp_sigma)],
        }


@dataclass(frozen=True)
class StackImages:
    """The sections on the stack grid: ``images`` ``(channels, slots, rows, cols)`` (the section
    image in [0, 1], then each further one), ``weights`` per pixel ``(slots, rows, cols)``,
    ``depths_um`` per slot along the slicing axis and the grid's ``rows_um`` and ``cols_um`` (the
    stack frame).
    """

    images: np.ndarray
    weights: np.ndarray
    depths_um: Array
    rows_um: Array
    cols_um: Array

    def grid(self) -> list[Array]:
        """The grid's coordinates per array axis: depths, rows, columns, um."""
        return [
            np.asarray(axis, np.float64) for axis in (self.depths_um, self.rows_um, self.cols_um)
        ]


@dataclass(frozen=True)
class StackFrame:
    """Where the stack stands in the atlas: ``rotation`` ``(3, 3)`` (rows: the slot, row and column
    axes in atlas um), ``origin_um`` and the ``slots`` index of each section.
    """

    rotation: Array
    origin_um: Array
    slots: tuple[int, ...]


@dataclass(frozen=True)
class FitRequest:
    """One stack fit: the ``atlas`` and ``atlas_image`` fitted to, the ``stack`` on its grid, its
    ``frame`` in the atlas, emlddmm's per-scale ``schedule``, the ``sorting`` values set for the
    pixel classes (the rest are emlddmm's own), ``white_slide`` (the background mean is 1 and the
    artifact mean 0; else the background mean is 0), ``mode`` (``stack``: the slots' planes locked;
    ``plane``: free), ``up_vector`` (the plane's up direction, for ``plane``), ``read_warp``
    (whether the 3-D warp is read as well as the affine), ``points`` (one ``(n, 2)`` array of
    stack (row, col) um per section where its map is read), ``device``, ``single_precision`` and
    ``out_of_plane`` (the warp may move points along the slicing axis).
    """

    atlas: str
    atlas_image: str
    stack: StackImages
    frame: StackFrame
    schedule: Schedule
    sorting: Sorting
    white_slide: bool
    mode: Mode
    read_warp: bool
    points: tuple[Array, ...]
    device: str
    single_precision: bool
    up_vector: tuple[float, ...] | None = None
    out_of_plane: bool = False


@dataclass(frozen=True)
class FitResult:
    """What a stack fit gives back: the fitted and starting ``affine`` of the stack (4 x 4, from
    atlas um about ``centre_um``), each slot's in-plane ``slice_affines`` (slots x 3 x 3), the
    final sorting ``match_weights``, ``background_weights``, ``artifact_weights`` (half
    precision), ``atlas_cut`` (the atlas image under every stack pixel of each section),
    ``warped_um`` and ``linear_um`` (per section, atlas um at its points with and without the warp,
    ``(n, 3)``), ``energy`` (``(iterations, 5)``: scale, iteration, total, mismatch,
    regularization; ``energy_captured``: one row per iteration run), ``chosen`` (the means,
    spreads and schedule it ran), the ``device``, ``peak_gpu_gb``, ``seconds`` and ``gpu_wait_s``.
    """

    affine: Array
    start_affine: Array
    centre_um: Array
    slice_affines: Array
    match_weights: np.ndarray
    background_weights: np.ndarray
    artifact_weights: np.ndarray
    atlas_cut: np.ndarray
    warped_um: tuple[np.ndarray, ...]
    linear_um: tuple[np.ndarray, ...]
    energy: Array
    energy_captured: bool
    chosen: Mapping[str, object]
    device: str
    peak_gpu_gb: float
    seconds: float
    gpu_wait_s: float


@dataclass(frozen=True)
class _AtlasStack:
    """Hold the atlas image and the stack's starting affine."""

    start: Array
    centre: Array
    axes: list[Array]
    image: Array


def method_of(request: FitRequest) -> StackLDDMMRegistration:
    """The stack fit a request asks for: its schedule, sorting, background and plane mode."""
    schedule, sorting = request.schedule, request.sorting
    channels = int(np.shape(request.stack.images)[0])
    blank = (0.0,) * (channels - 1)
    background = (float(request.white_slide), *blank)
    artifact = (0.0, *blank) if request.white_slide else None
    plane = request.mode == "plane"
    return StackLDDMMRegistration(
        kernel_um=schedule.kernel_um,
        velocity_spacing_um=schedule.velocity_size_um,
        regularizer_sd=schedule.warp_sigma,
        iterations=schedule.iterations,
        moving_shrink_factors=schedule.down_atlas,
        fixed_shrink_factors=schedule.down_stack,
        learning_rate=schedule.warp_step,
        warp_start=schedule.warp_start,
        affine_learning_rate=schedule.affine_step,
        slice_learning_rate=schedule.slice_step,
        contrast_block=schedule.local_contrast,
        matching_sd=1.0 if sorting.match_sd is None else sorting.match_sd,
        background_sd=2.0 if sorting.background_sd is None else sorting.background_sd,
        artifact_sd=5.0 if sorting.artifact_sd is None else sorting.artifact_sd,
        background_mean=background if sorting.background_mean is None else sorting.background_mean,
        artifact_mean=artifact if sorting.artifact_mean is None else sorting.artifact_mean,
        lock_slice_axis=not plane,
        out_of_plane=request.out_of_plane,
        up_vector=None if request.up_vector is None else _triple(request.up_vector),
        device=request.device,
        dtype="float32" if request.single_precision else "float64",
    )


def run(request: FitRequest) -> FitResult:
    """Run one stack fit on the stack the call prepared."""
    import torch

    started = time.monotonic()
    device = resolve_device(request.device)
    atlas = _atlas_stack(request)
    stack = request.stack
    method = method_of(request)
    fixed = _image(np.moveaxis(np.asarray(stack.images, np.float64), 0, -1), stack.grid())
    moving = _image(atlas.image[0], atlas.axes)
    peak_gpu_gb = 0.0
    try:
        if on_gpu(device):
            torch.cuda.reset_peak_memory_stats()
        result = method.register(
            fixed,
            moving,
            initial_transform=AffineTransform(np.linalg.inv(atlas.start)),
            fixed_mask=np.asarray(stack.weights, np.float64),
        )
        if on_gpu(device):
            peak_gpu_gb = torch.cuda.max_memory_allocated() / GB
    finally:
        if on_gpu(device):
            torch.cuda.empty_cache()
    record = result.parameters["StackLDDMMRegistration"]
    affine = np.asarray(record["affine"], np.float64)
    if request.mode == "stack" and not np.allclose(affine[0], atlas.start[0]):
        raise RuntimeError("the locked slice axis moved")
    turns = np.asarray(record["slice_affines"], np.float64)
    depths = np.asarray(stack.depths_um, np.float64)
    linear = AffineTransform(np.linalg.inv(affine)) @ SliceAffineTransform(
        depths, np.linalg.inv(turns)
    )
    whole = result.transform if request.read_warp else linear
    warped = [
        _atlas_um(whole, depths[slot], points) + atlas.centre for slot, points in _read(request)
    ]
    straight = [
        _atlas_um(linear, depths[slot], points) + atlas.centre for slot, points in _read(request)
    ]
    energy = np.asarray(record["energy"], np.float64)
    return FitResult(
        affine=affine,
        start_affine=atlas.start,
        centre_um=atlas.centre,
        slice_affines=turns,
        match_weights=np.asarray(record["matching_weights"]).astype(np.float16),
        background_weights=np.asarray(record["background_weights"]).astype(np.float16),
        artifact_weights=np.asarray(record["artifact_weights"]).astype(np.float16),
        atlas_cut=_atlas_cut(whole, moving, request),
        warped_um=tuple(points.astype(np.float32) for points in warped),
        linear_um=tuple(points.astype(np.float32) for points in straight),
        energy=energy,
        energy_captured=len(energy) == sum(request.schedule.iterations),
        chosen={
            "muA": record["artifact_mean"],
            "muB": record["background_mean"],
            "sigmaM": record["matching_sd"],
            "sigmaB": record["background_sd"],
            "sigmaA": record["artifact_sd"],
            "cfg": request.schedule.keywords(),
        },
        device=f"{device} {method.dtype}",
        peak_gpu_gb=peak_gpu_gb,
        seconds=time.monotonic() - started,
        gpu_wait_s=float(record["gpu_wait_s"]),
    )


def _triple(values: tuple[float, ...]) -> tuple[float, float, float]:
    """Three numbers as a 3-vector."""
    first, second, third = (float(value) for value in values)
    return first, second, third


def _image(values: np.ndarray, axes: list[Array]) -> Image:
    """A 3-D image over *axes* (one per array axis, evenly spaced)."""
    affine = np.zeros((4, 4))
    affine[3, 3] = 1.0
    for k, axis in enumerate(axes):
        affine[k, 2 - k] = float(axis[1] - axis[0]) if len(axis) > 1 else 1.0
        affine[k, 3] = float(axis[0])
    return Image(values, affine)


def _read(request: FitRequest) -> list[tuple[int, Array]]:
    """Each section's slot and the stack ``(row, col)`` um its map is read at."""
    return [
        (slot, np.asarray(points, np.float64).reshape(-1, 2))
        for slot, points in zip(request.frame.slots, request.points, strict=True)
    ]


def _atlas_um(transform: Transform, depth_um: float, points: Array) -> Array:
    """``(n, 3)``: stack ``(row, col)`` um on the plane at *depth_um* carried to the atlas."""
    lifted = np.concatenate([np.full((len(points), 1), depth_um), points], axis=1)
    return transform.transform_points(lifted) if len(points) else np.zeros((0, 3))


def _atlas_stack(request: FitRequest) -> _AtlasStack:
    """Read the atlas image and place the stack on it."""
    atlas = averaged_image(request.atlas, request.atlas_image)
    image = atlas.image[None].astype(np.float64)
    image /= max(float(np.mean(np.abs(image))), 1e-12)
    centre = np.asarray(atlas.centre, np.float64)
    axes = [np.asarray(axis, np.float64) - c for axis, c in zip(atlas.axes, centre, strict=True)]
    rotation = np.asarray(request.frame.rotation, np.float64)
    origin = np.asarray(request.frame.origin_um, np.float64)
    start = np.eye(4)
    start[:3, :3] = rotation
    start[:3, 3] = -rotation @ (origin - centre)
    return _AtlasStack(start, centre, axes, image)


def _atlas_cut(transform: Transform, moving: Image, request: FitRequest) -> np.ndarray:
    """Sample the atlas image under every stack pixel of each section."""
    stack = request.stack
    rows, cols = np.meshgrid(stack.rows_um, stack.cols_um, indexing="ij")
    pixels = np.stack([rows.ravel(), cols.ravel()], -1)
    depths = np.asarray(stack.depths_um, np.float64)
    shape = (len(stack.rows_um), len(stack.cols_um))
    cut = np.zeros((len(request.frame.slots), *shape), np.float32)
    for i, slot in enumerate(request.frame.slots):
        points = _atlas_um(transform, depths[slot], pixels)
        cut[i] = moving.values_at(points, order=1, fill=None).reshape(shape)
    return cut
