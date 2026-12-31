"""The registrations the tests run: LangSlice's methods on each section's images (the fixed
image of real tissue equalized by CLAHE as its opening image was), with their intensities
brought to 0..1, resampled to a pixel size and with an edge channel, made here and given to
``register`` as a script makes them."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from langslice import engines
from langslice.core.atlas.planes import SlicePlane
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    RegistrationMethod,
    channels,
    collapsed,
    resampled,
)
from langslice.core.geometry.transforms import Transform
from langslice.core.refusal import RefusedError
from langslice.engines import (
    ElastixAffineRegistration,
    ElastixBSplineRegistration,
    FireantsSyNRegistration,
)
from langslice.engines.registration import sections_of
from langslice.job.atlas import Atlas
from langslice.job.given_images import fixed_image_from, moving_image_from
from langslice.job.registration import Failed, Registration, Registrations
from langslice.job.section import Section

COARSE_UM = 40.0
COARSE_ITERATIONS = (80, 50, 25)
EDGE_SIGMA_UM = 30.0
MOVING_TOP_PERCENTILE = 99.5
FIXED_WINDOW_PERCENTILES = (1.0, 99.0)
CLAHE_CLIP = 4.0
CLAHE_TILES = (8, 8)
LEAST_PX = 8
PREPARING = ("fixed", "moving", "initial_transform", "equalize")


@dataclass(frozen=True)
class Prepared:
    """A section's fixed and moving images as the fits take them, and the initial transform the
    moving image was read through onto the fixed image's grid."""

    fixed: Image
    moving: Image
    initial: Transform


def _stacked(layers: list[np.ndarray]) -> np.ndarray:
    held = layers[0] if len(layers) == 1 else np.stack(layers, axis=-1)
    return np.ascontiguousarray(held, dtype=np.float32)


def _edge(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gradient magnitude after a light Gaussian, scaled to 0..1 by its 99th percentile."""
    smooth = cv2.GaussianBlur(np.asarray(image, np.float32), (0, 0), max(sigma_px, 0.5))
    magnitude = np.hypot(
        cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    )
    top = float(np.percentile(magnitude, 99.0))
    return np.zeros_like(magnitude) if top <= 0 else np.clip(magnitude / top, 0.0, 1.0)


def _equalized(layer: np.ndarray) -> np.ndarray:
    """*layer* through OpenCV's CLAHE (clip 4 on 8x8 tiles) on its 0..255 range."""
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILES)
    top = float(layer.max()) or 1.0
    grey = np.clip(layer / top * 255.0, 0, 255).astype(np.uint8)
    return clahe.apply(grey).astype(np.float32)


def _working_grid(fixed: Image, spacing_um: float) -> Image:
    """A grid of about *spacing_um* over *fixed* (never finer), at least ``LEAST_PX`` a side."""
    step = float(fixed.spacing[0])
    width, height = fixed.size
    factor = min(1.0, step / (spacing_um / 1000.0))
    size = (max(LEAST_PX, round(width * factor)), max(LEAST_PX, round(height * factor)))
    sx, sy = step * width / size[0], step * height / size[1]
    origin = np.array([0.5 * sx - 0.5 * step, 0.5 * sy - 0.5 * step]) + fixed.origin
    affine = np.array([[sx, 0.0, origin[0]], [0.0, sy, origin[1]], [0.0, 0.0, 1.0]])
    return Image.grid((size[1], size[0]), affine)


def _initial(section: Section, plane: SlicePlane, given: Transform | Registration | None) -> Any:
    if given is None or isinstance(given, Registration):
        return section.transform(plane, initial_transform=given)
    return given


def prepared(
    section: Section,
    *,
    plane: SlicePlane | None = None,
    fixed: Any = "preprocessed",
    moving: Any = "nissl",
    initial_transform: Transform | Registration | None = None,
    spacing_um: float = 20.0,
    edges: bool = True,
    equalize: bool = False,
) -> Prepared:
    """The section's images at *plane* (its own by default): the moving image's channels divided
    by their top percentile inside the atlas brain; the fixed image's channels (with *equalize*
    through CLAHE first, as real tissue's opening image was) area-averaged onto a grid of
    *spacing_um* (at the brain's size) and stretched to 0..1; the moving image read onto that
    grid through the initial transform (an affine); and with *edges* an edge channel after the
    first on each side."""
    scale = float(section.reach.run.workspace.brain_scale)
    plane = section.slice_plane if plane is None else plane
    native = moving_image_from(moving, section, plane)
    labels = Atlas(section.reach.run, section.reach.records).reslice(plane, "annotation")
    brain = np.asarray(labels.array) > 0
    scaled = []
    for layer in np.moveaxis(channels(native), -1, 0):
        inside = layer[brain & (layer > 0)]
        top = float(np.percentile(inside, MOVING_TOP_PERCENTILE)) if inside.size else 0.0
        scaled.append(np.clip(layer / top, 0.0, 1.0) if top > 0 else np.zeros_like(layer))
    image = fixed_image_from(fixed, section)
    working = _working_grid(image, spacing_um * scale)
    shape = (working.shape[1], working.shape[0])
    fixed_layers = []
    for layer in np.moveaxis(channels(image), -1, 0):
        equalized = _equalized(layer) if equalize else layer.astype(np.float32)
        same = equalized.shape[::-1] == shape
        down = equalized if same else cv2.resize(equalized, shape, interpolation=cv2.INTER_AREA)
        low, high = np.percentile(down, FIXED_WINDOW_PERCENTILES)
        fixed_layers.append(np.clip((down - low) / max(float(high - low), 1e-6), 0.0, 1.0))
    initial = _initial(section, plane, initial_transform)
    linear = collapsed(initial)
    if linear is None:
        raise RefusedError("the tests' preparation reads the moving image through an affine")
    on_working = resampled(native.with_array(_stacked(scaled)), linear, working)
    moving_layers = list(np.moveaxis(channels(working.with_array(on_working)), -1, 0))
    if edges:
        sigma_px = EDGE_SIGMA_UM * scale / 1000.0 / float(np.mean(working.spacing))
        fixed_layers.insert(1, _edge(fixed_layers[0], sigma_px))
        moving_layers.insert(1, _edge(moving_layers[0], sigma_px))
    return Prepared(
        fixed=working.with_array(_stacked(fixed_layers)),
        moving=Image(_stacked(moving_layers), linear.matrix @ working.affine),
        initial=initial,
    )


def _at(section: Section, method: RegistrationMethod, plane: SlicePlane, **given: Any) -> Any:
    """The section fitted at another *plane* than its own, stage by stage, and held there."""
    try:
        images = prepared(section, plane=plane, **given)
        result = method.register(images.fixed, images.moving, initial_transform=images.initial)
        return Registrations([section.registration_from(result, plane)])
    except (RefusedError, RuntimeError, ValueError) as exc:
        refusal = exc if isinstance(exc, RefusedError) else RefusedError(str(exc))
        return Registrations([], [Failed(section.id, plane.position_mm, plane.angles, refusal)])


def registered(
    sections: Section | Sequence[Section],
    method: RegistrationMethod,
    *,
    spacing_um: float = 20.0,
    edges: bool = True,
    at: SlicePlane | Mapping[str, SlicePlane] | None = None,
    **given: Any,
) -> Registrations:
    """*method* over the sections, each prepared on its own (:func:`prepared`) and registered by
    ``register``, or fitted at its plane of *at*."""
    made: list[Registration] = []
    failed: list[Failed] = []
    preparing = {key: given.pop(key) for key in PREPARING if key in given}
    for section in sections_of(sections):
        plane = at.get(section.id) if isinstance(at, Mapping) else at
        if plane is not None:
            one = _at(section, method, plane, spacing_um=spacing_um, edges=edges, **preparing)
        else:
            try:
                images = prepared(section, spacing_um=spacing_um, edges=edges, **preparing)
            except RefusedError as refusal:
                failed.append(Failed(section.id, None, None, refusal))
                continue
            one = engines.register(
                section,
                method,
                fixed=images.fixed,
                moving=images.moving,
                initial_transform=images.initial,
                **given,
            )
        made.extend(one)
        failed.extend(one.failed)
    return Registrations(made, failed)


def elastix(
    sections: Section | Sequence[Section],
    *,
    transform: Any = "affine",
    parameters: Mapping[str, Any] | None = None,
    edges: bool = True,
    **given: Any,
) -> Registrations:
    """The Elastix affine on the prepared sections."""
    method = ElastixAffineRegistration(transform=transform, parameters=parameters)
    return registered(sections, method, edges=edges, **given)


def fireants(sections: Any, *, coarse: bool = True, **given: Any) -> Registrations:
    """FireANTs SyN on the prepared sections, coarse by default."""
    first = sections_of(sections)[0]
    scale = float(first.reach.run.workspace.brain_scale)
    method = FireantsSyNRegistration(smoothness_um=80.0 * scale, correlation_radius_um=80.0 * scale)
    if coarse:
        method = dataclasses.replace(method, iterations=COARSE_ITERATIONS)
    return registered(sections, method, spacing_um=COARSE_UM if coarse else 20.0, **given)


def elastix_bspline(sections: Any, **given: Any) -> Registrations:
    """Elastix's B-spline on the prepared sections without edges."""
    return registered(sections, ElastixBSplineRegistration(), edges=False, **given)
