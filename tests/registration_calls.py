"""The registrations the tests run: LangSlice's methods on each section's images (real tissue's
fixed image equalized by CLAHE as its opening image was), brought to 0..1, resampled to a pixel
size and with an edge channel, made here and given to ``register`` as a script makes them."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import numpy as np

from langslice import engines
from langslice.core.atlas.planes import SlicePlane
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    RegistrationMethod,
    channels,
    resampled,
)
from langslice.core.geometry.transforms import as_affine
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
LEAST_PX = 8
PREPARING = ("fixed", "moving", "initial_transform", "equalize")


def _stacked(layers: list[np.ndarray]) -> np.ndarray:
    held = layers[0] if len(layers) == 1 else np.stack(layers, axis=-1)
    return np.ascontiguousarray(held, dtype=np.float32)


def _edge(image: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gradient magnitude after a light Gaussian, scaled to 0..1 by its 99th percentile."""
    smooth = cv2.GaussianBlur(np.asarray(image, np.float32), (0, 0), max(sigma_px, 0.5))
    magnitude = np.hypot(*(cv2.Sobel(smooth, cv2.CV_32F, dx, 1 - dx, ksize=3) for dx in (1, 0)))
    top = float(np.percentile(magnitude, 99.0))
    return np.zeros_like(magnitude) if top <= 0 else np.clip(magnitude / top, 0.0, 1.0)


def _equalized(layer: np.ndarray) -> np.ndarray:
    """*layer* through OpenCV's CLAHE (clip 4 on 8x8 tiles) on its 0..255 range."""
    grey = np.clip(layer / (float(layer.max()) or 1.0) * 255.0, 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(grey).astype(np.float32)


def _working_grid(fixed: Image, spacing_um: float) -> Image:
    """A grid of about *spacing_um* over *fixed* (never finer), at least ``LEAST_PX`` a side."""
    step = float(fixed.spacing[0])
    width, height = fixed.size
    factor = min(1.0, step / (spacing_um / 1000.0))
    size = (max(LEAST_PX, round(width * factor)), max(LEAST_PX, round(height * factor)))
    sx, sy = step * width / size[0], step * height / size[1]
    x0, y0 = np.array([0.5 * sx - 0.5 * step, 0.5 * sy - 0.5 * step]) + fixed.origin
    return Image.grid((size[1], size[0]), np.array([[sx, 0, x0], [0, sy, y0], [0, 0, 1.0]]))


def prepared(
    section: Section,
    *,
    plane: SlicePlane | None = None,
    fixed: Any = "preprocessed",
    moving: Any = "nissl",
    initial_transform: Any = None,
    spacing_um: float = 20.0,
    edges: bool = True,
    equalize: bool = False,
) -> tuple[Image, Image, Any]:
    """The fixed image, the moving image read onto its grid and the initial transform: moving
    channels divided by their top percentile inside the atlas brain; fixed channels (with
    *equalize* through CLAHE first) area-averaged onto a grid of *spacing_um* (at the brain's
    size) and windowed to 0..1; with *edges* an edge channel after the first on each side."""
    scale = float(section.reach.run.workspace.brain_scale)
    plane = section.slice_plane if plane is None else plane
    native = moving_image_from(moving, section, plane)
    labels = Atlas(section.reach).reslice(plane, "annotation")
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
        held = _equalized(layer) if equalize else layer.astype(np.float32)
        if held.shape[::-1] != shape:
            held = cv2.resize(held, shape, interpolation=cv2.INTER_AREA)
        low, high = np.percentile(held, FIXED_WINDOW_PERCENTILES)
        fixed_layers.append(np.clip((held - low) / max(float(high - low), 1e-6), 0.0, 1.0))
    initial = initial_transform
    if initial is None or isinstance(initial, Registration):
        initial = section.transform(plane, initial_transform=initial)
    linear = as_affine(initial)
    if linear is None:
        raise RefusedError("the tests' preparation reads the moving image through an affine")
    on_working = resampled(native.with_array(_stacked(scaled)), linear, working)
    moving_layers = list(np.moveaxis(channels(working.with_array(on_working)), -1, 0))
    if edges:
        sigma_px = EDGE_SIGMA_UM * scale / 1000.0 / float(np.mean(working.spacing))
        fixed_layers.insert(1, _edge(fixed_layers[0], sigma_px))
        moving_layers.insert(1, _edge(moving_layers[0], sigma_px))
    moving_image = Image(_stacked(moving_layers), linear.matrix @ working.affine)
    return working.with_array(_stacked(fixed_layers)), moving_image, initial


def _registered_one(
    section: Section,
    method: RegistrationMethod,
    plane: SlicePlane | None,
    preparing: dict[str, Any],
    given: dict[str, Any],
) -> Registrations:
    """One prepared section registered by ``register``, or fitted by *method* at *plane*."""
    fixed, moving, initial = prepared(section, plane=plane, **preparing)
    if plane is None:
        return engines.register(
            section, method, fixed=fixed, moving=moving, initial_transform=initial, **given
        )
    result = method.register(fixed, moving, initial_transform=initial)
    return Registrations([section.registration_from(result, plane)])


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
    ``register``, or fitted by the method itself at its plane of *at* and held there."""
    made: list[Registration] = []
    failed: list[Failed] = []
    preparing = {key: given.pop(key) for key in PREPARING if key in given}
    preparing |= {"spacing_um": spacing_um, "edges": edges}
    for section in sections_of(sections):
        plane = at.get(section.id) if isinstance(at, Mapping) else at
        try:
            one = _registered_one(section, method, plane, preparing, given)
        except (RefusedError, RuntimeError, ValueError) as exc:
            refusal = exc if isinstance(exc, RefusedError) else RefusedError(str(exc))
            where = (None, None) if plane is None else (plane.position_mm, plane.angles)
            failed.append(Failed(section.id, *where, refusal))
            continue
        made.extend(one)
        failed.extend(one.failed)
    return Registrations(made, failed)


def elastix(
    sections: Any, *, transform: Any = "affine", parameters: Any = None, **given: Any
) -> Registrations:
    """The Elastix affine on the prepared sections."""
    method = ElastixAffineRegistration(transform=transform, parameters=parameters)
    return registered(sections, method, **given)


def fireants(sections: Any, *, coarse: bool = True, **given: Any) -> Registrations:
    """FireANTs SyN on the prepared sections, coarse by default."""
    scale = float(sections_of(sections)[0].reach.run.workspace.brain_scale)
    method = FireantsSyNRegistration(smoothness_um=80.0 * scale, correlation_radius_um=80.0 * scale)
    if coarse:
        method = dataclasses.replace(method, iterations=COARSE_ITERATIONS)
    return registered(sections, method, spacing_um=COARSE_UM if coarse else 20.0, **given)


def elastix_bspline(sections: Any, **given: Any) -> Registrations:
    """Elastix's B-spline on the prepared sections without edges."""
    return registered(sections, ElastixBSplineRegistration(), edges=False, **given)
