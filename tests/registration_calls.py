"""The registrations the tests run: LangSlice's methods on the sections equalized by CLAHE as
the opening image was, with each image's intensities brought to 0..1, resampled to a pixel size
and with an edge channel, as a script writes them."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import cv2
import numpy as np

from langslice import engines
from langslice.core.geometry.registration import Preprocess, RegistrationInputs, channels
from langslice.engines import (
    ElastixAffineRegistration,
    ElastixBSplineRegistration,
    FireantsSyNRegistration,
)
from langslice.engines.stain import EdgeChannel, ResampleToSpacing

COARSE_UM = 40.0
COARSE_ITERATIONS = (80, 50, 25)
EDGE_SIGMA_UM = 30.0
MOVING_TOP_PERCENTILE = 99.5
FIXED_WINDOW_PERCENTILES = (1.0, 99.0)
CLAHE_CLIP = 4.0
CLAHE_TILES = (8, 8)


def _scale(sections: Any) -> float:
    first = sections if not isinstance(sections, (list, tuple)) else sections[0]
    return float(first.reach.run.workspace.brain_scale)


def _stacked(layers: list[np.ndarray]) -> np.ndarray:
    return layers[0] if len(layers) == 1 else np.stack(layers, axis=-1)


def scale_moving(inputs: RegistrationInputs) -> RegistrationInputs:
    """Each moving channel divided by its top percentile of nonzero pixels inside the atlas
    brain, clipped to 0..1."""
    values = channels(inputs.moving)
    brain = np.ones(values.shape[:2], dtype=bool)
    if inputs.labels is not None:
        labels = np.asarray(inputs.labels.array)
        if labels.shape[:2] != values.shape[:2]:
            labels = cv2.resize(labels.astype(np.float32), values.shape[1::-1], cv2.INTER_NEAREST)
        brain = labels > 0
    layers = []
    for k in range(values.shape[-1]):
        layer = values[..., k]
        inside = layer[brain & (layer > 0)]
        top = float(np.percentile(inside, MOVING_TOP_PERCENTILE)) if inside.size else 0.0
        scaled = np.clip(layer / top, 0.0, 1.0) if top > 0 else np.zeros_like(layer)
        layers.append(scaled.astype(np.float32))
    return replace(inputs, moving=inputs.moving.with_array(_stacked(layers)))


def equalize_fixed(inputs: RegistrationInputs) -> RegistrationInputs:
    """Each fixed channel through OpenCV's CLAHE (clip 4 on 8x8 tiles) on its 0..255 range."""
    values = channels(inputs.fixed)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILES)
    layers = []
    for k in range(values.shape[-1]):
        layer = values[..., k]
        top = float(layer.max()) or 1.0
        grey = np.clip(layer / top * 255.0, 0, 255).astype(np.uint8)
        layers.append(clahe.apply(grey).astype(np.float32))
    return replace(inputs, fixed=inputs.fixed.with_array(_stacked(layers)))


def window_fixed(inputs: RegistrationInputs) -> RegistrationInputs:
    """Each fixed channel stretched to 0..1 between its window percentiles, clipped."""
    values = channels(inputs.fixed)
    layers = []
    for k in range(values.shape[-1]):
        low, high = np.percentile(values[..., k], FIXED_WINDOW_PERCENTILES)
        stretched = (values[..., k] - low) / max(float(high - low), 1e-6)
        layers.append(np.clip(stretched, 0.0, 1.0).astype(np.float32))
    return replace(inputs, fixed=inputs.fixed.with_array(_stacked(layers)))


def stain(
    sections: Any, *, edges: bool = True, spacing_um: float = 20.0, equalize: bool = False
) -> tuple[Preprocess, ...]:
    """The sections with their intensities on 0..1, resampled to *spacing_um*, with an edge
    channel, at their brain size; with *equalize*, the fixed image through CLAHE first, as the
    opening image of real tissue was."""
    scale = _scale(sections)
    steps = (scale_moving, ResampleToSpacing(spacing_um * scale), window_fixed)
    steps = (equalize_fixed, *steps) if equalize else steps
    return (*steps, EdgeChannel(EDGE_SIGMA_UM * scale)) if edges else steps


def elastix(
    sections: Any,
    *,
    transform: str = "affine",
    parameters: Mapping[str, Any] | None = None,
    edges: bool = True,
    equalize: bool = False,
    **slots: Any,
) -> Any:
    """The Elastix affine on the resampled sections (*equalize*: as :func:`stain`)."""
    method = ElastixAffineRegistration(transform=transform, parameters=parameters)
    prep = stain(sections, edges=edges, equalize=equalize)
    return engines.register(sections, method, preprocess=prep, **slots)


def fireants(sections: Any, *, coarse: bool = True, **slots: Any) -> Any:
    """FireANTs SyN on the resampled sections, coarse by default."""
    scale = _scale(sections)
    method = (
        FireantsSyNRegistration(
            smoothness_um=80.0 * scale,
            correlation_radius_um=80.0 * scale,
            iterations=COARSE_ITERATIONS,
        )
        if coarse
        else FireantsSyNRegistration(smoothness_um=80.0 * scale, correlation_radius_um=80.0 * scale)
    )
    prep = stain(sections, spacing_um=COARSE_UM if coarse else 20.0)
    return engines.register(sections, method, preprocess=prep, **slots)


def elastix_bspline(sections: Any, **slots: Any) -> Any:
    """Elastix's B-spline on the resampled sections without edges."""
    return engines.register(
        sections,
        ElastixBSplineRegistration(),
        preprocess=stain(sections, edges=False),
        **slots,
    )
