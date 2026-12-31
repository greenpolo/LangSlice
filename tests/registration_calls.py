"""The registrations the tests run: LangSlice's methods on the sections resampled to a pixel size,
with an edge channel, as a script writes them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langslice import engines
from langslice.core.geometry.registration import Preprocess
from langslice.engines import (
    ElastixAffineRegistration,
    ElastixBSplineRegistration,
    FireantsSyNRegistration,
)
from langslice.engines.stain import EdgeChannel, ResampleToSpacing

COARSE_UM = 40.0
COARSE_ITERATIONS = (80, 50, 25)
EDGE_SIGMA_UM = 30.0


def _scale(sections: Any) -> float:
    first = sections if not isinstance(sections, (list, tuple)) else sections[0]
    return float(first.reach.run.workspace.brain_scale)


def stain(sections: Any, *, edges: bool = True, spacing_um: float = 20.0) -> tuple[Preprocess, ...]:
    """The sections resampled to *spacing_um*, with an edge channel, at their brain size."""
    scale = _scale(sections)
    resampled = ResampleToSpacing(spacing_um * scale)
    return (resampled, EdgeChannel(EDGE_SIGMA_UM * scale)) if edges else (resampled,)


def elastix(
    sections: Any,
    *,
    transform: str = "affine",
    parameters: Mapping[str, Any] | None = None,
    edges: bool = True,
    **slots: Any,
) -> Any:
    """The Elastix affine on the resampled sections."""
    method = ElastixAffineRegistration(transform=transform, parameters=parameters)
    return engines.register(sections, method, preprocess=stain(sections, edges=edges), **slots)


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
