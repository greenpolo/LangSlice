"""Run emlddmm's stack fit on LangSlice's own LDDMM, for ``langslice.engines.emlddmm``.

The fit is :class:`~langslice.engines._lddmm.stack.StackLDDMMRegistration`
(emlddmm's slice-matching energy and steps, Tward et al., Front Neurosci
14:52, 2020), given the stack and the atlas image as 3-D images and the
published example's schedule. The call prepares every image and the stack's
frame; this module builds the method, runs it and reads its result at the
points the call asks for.

:func:`run` takes a :class:`FitRequest` and gives a :class:`FitResult`. The
request holds the stack (:class:`StackImages`: the sections on the stack
grid, in [0, 1], and the weight, 1 where a section holds data, 0 on empty
slots, outside the image and on marked damage), the stack's frame
(:class:`StackFrame`), the atlas image (``atlas`` and ``atlas_image``: a
BrainGlobe atlas and its ``template``, one of its additional references or the
borrowed Nissl), the per-scale schedule (:class:`Schedule`), the sorting, and
the points where each section's map is read. The mode is ``stack`` (the slots'
planes locked) or ``plane`` (the plane free, kept upright).
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform, Transform
from langslice.engines._lddmm.stack import SliceAffineTransform, StackLDDMMRegistration
from langslice.engines._shared.atlas_average import averaged_image
from langslice.engines._shared.devices import on_gpu, resolve_device
from langslice.engines._shared.sorting import Sorting

GB = 1e9
Mode = Literal["stack", "plane"]
Array = np.ndarray


@dataclass(frozen=True)
class Schedule:
    """Hold emlddmm's keyword arguments per scale (the coarse, middle and fine).

    Parameters
    ----------
    iterations
        The steps at each scale.
    kernel_um
        The width of the kernel that smooths the warp's velocity (``a``), um.
    velocity_size_um
        The velocity field's grid spacing (``dv``), um.
    warp_start
        The iteration the warp starts at (``v_start``); a number past the
        steps leaves it off.
    warp_step, affine_step, slice_step
        The gradient-descent steps of the warp (``ev``), the stack's affine
        (``eA``) and each slice's in-plane affine (``eA2d``).
    warp_sigma
        The warp's freedom (``sigmaR``).
    down_atlas, down_stack
        How much each scale downsamples the atlas and the stack, per axis.
    local_contrast
        The block of the contrast fit, in pixels per axis.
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
    """Hold the sections on the stack grid.

    Parameters
    ----------
    images
        The sections, ``(channels, slots, rows, cols)``: the section image in [0, 1], then
        each further section image.
    weights
        The weight of each pixel, ``(slots, rows, cols)``.
    depths_um
        Each slot's coordinate along the slicing axis, um.
    rows_um, cols_um
        The grid's row and column coordinates, um (the stack frame).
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
    """Hold where the stack stands in the atlas.

    Parameters
    ----------
    rotation
        ``(3, 3)``, rows: the stack's slot axis, row axis, column axis in
        atlas um.
    origin_um
        The atlas point at the stack's origin, um.
    slots
        The slot index of each section.
    """

    rotation: Array
    origin_um: Array
    slots: tuple[int, ...]


@dataclass(frozen=True)
class FitRequest:
    """Hold one stack fit.

    Parameters
    ----------
    atlas, atlas_image
        The BrainGlobe atlas and the image of it fitted to.
    stack
        The sections on the stack grid.
    frame
        The stack's place in the atlas.
    schedule
        emlddmm's per-scale arguments.
    sorting
        The values set for the pixel classes (the rest are emlddmm's own).
    white_slide
        Whether the slide is white: the background mean is 1 and the artifact
        mean 0; else the background mean is 0.
    mode
        ``stack`` (the slots' planes locked) or ``plane`` (the plane free).
    up_vector
        The plane's up direction, for ``plane``.
    read_warp
        Whether the 3-D warp is read as well as the affine.
    points
        Where each section's map is read, one ``(n, 2)`` array of stack
        (row, col) um per section.
    device
        ``auto``, ``cpu``, ``cuda`` or a numbered GPU.
    single_precision
        Whether the fit runs at float32 rather than float64.
    out_of_plane
        Whether the warp may move points along the slicing axis (emlddmm's
        ``out_of_plane``; its default), not only within each section's plane.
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
    """Hold what a stack fit gives back.

    Parameters
    ----------
    affine, start_affine
        The fitted and the starting affine of the stack (4 x 4), from atlas um
        about ``centre_um``.
    centre_um
        The atlas volume's centre the affines are about, um.
    slice_affines
        Each slot's in-plane affine (slots x 3 x 3).
    match_weights, background_weights, artifact_weights
        The final sorting, ``(slots, rows, cols)``, half precision.
    atlas_cut
        The atlas image under every stack pixel of each section, through the
        whole fit, ``(sections, rows, cols)``.
    warped_um, linear_um
        Per section, the atlas um at its points with and without the warp,
        ``(n, 3)``.
    energy
        The fit's record, ``(iterations, 5)``: scale, iteration, total,
        mismatch, regularization.
    energy_captured
        Whether the record has one row per iteration run.
    chosen
        The means and spreads the fit took and the schedule it ran.
    device
        The device and precision the fit ran at.
    peak_gpu_gb
        The most GPU memory the fit held.
    seconds
        How long the call took.
    gpu_wait_s
        How long it waited for the GPU queue.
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
    """Hold the atlas image and the stack's starting affine.

    Parameters
    ----------
    start
        The stack's starting affine (4 x 4, atlas um about the volume's
        centre to stack um).
    centre
        The atlas volume's centre, um.
    axes
        The atlas image's axes about its centre, um.
    image
        The atlas image over its mean, with a leading channel axis.
    """

    start: Array
    centre: Array
    axes: list[Array]
    image: Array


def method_of(request: FitRequest) -> StackLDDMMRegistration:
    """The stack fit a request asks for: its schedule, its sorting, the
    slide's background, and the plane locked (``stack``) or free and upright
    (``plane``)."""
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
    """Run one stack fit on the stack the call prepared.

    Parameters
    ----------
    request
        The stack, the schedule and the points to read.

    Returns
    -------
    FitResult
        The fit's results.
    """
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
    """A 3-D image over *axes* (one per array axis, evenly spaced), physical
    axis ``k`` along array axis ``k``."""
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
    """``(n, 3)``: stack ``(row, col)`` um on the plane at *depth_um* carried
    to the atlas, um about its centre."""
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
