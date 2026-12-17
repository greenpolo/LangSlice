"""The registrations the tests run: LangSlice's methods with the stain-fit
preparation named, as a script that wants the old fits' inputs writes them."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langslice import engines
from langslice.engines import (
    ElastixAffineRegistration,
    ElastixBSplineRegistration,
    FireantsAffineRegistration,
    FireantsGreedyRegistration,
    FireantsSyNRegistration,
    StainPreprocessing,
)

COARSE_UM = 40.0
COARSE_ITERATIONS = (80, 50, 25)


def _scale(sections: Any) -> float:
    first = sections if not isinstance(sections, (list, tuple)) else sections[0]
    return float(first.reach.run.workspace.brain_scale)


def stain(sections: Any, *, edges: bool = True, spacing_um: float = 20.0) -> StainPreprocessing:
    """The stain-fit preparation at the sections' brain size."""
    return StainPreprocessing(spacing_um=spacing_um, edges=edges).scaled(_scale(sections))


def elastix(
    sections: Any,
    *,
    transform: str = "affine",
    parameters: Mapping[str, Any] | None = None,
    edges: bool = True,
    **slots: Any,
) -> Any:
    """The Elastix affine on the stain-fit preparation."""
    method = ElastixAffineRegistration(transform=transform, parameters=parameters)
    return engines.register(sections, method, preprocess=(stain(sections, edges=edges),), **slots)


def fireants_affine(sections: Any, **slots: Any) -> Any:
    """FireANTs' affine on the stain-fit preparation."""
    method = FireantsAffineRegistration(correlation_radius_um=80.0 * _scale(sections))
    return engines.register(sections, method, preprocess=(stain(sections),), **slots)


def fireants(sections: Any, *, greedy: bool = False, coarse: bool = True, **slots: Any) -> Any:
    """FireANTs SyN (or Greedy) on the stain-fit preparation, coarse by default."""
    scale = _scale(sections)
    kind = FireantsGreedyRegistration if greedy else FireantsSyNRegistration
    method = (
        kind(
            smoothness_um=80.0 * scale,
            correlation_radius_um=80.0 * scale,
            iterations=COARSE_ITERATIONS,
        )
        if coarse
        else kind(smoothness_um=80.0 * scale, correlation_radius_um=80.0 * scale)
    )
    prep = stain(sections, spacing_um=COARSE_UM if coarse else 20.0)
    return engines.register(sections, method, preprocess=(prep,), **slots)


def elastix_bspline(sections: Any, **slots: Any) -> Any:
    """Elastix's B-spline on the stain-fit preparation without edges."""
    return engines.register(
        sections,
        ElastixBSplineRegistration(),
        preprocess=(stain(sections, edges=False),),
        **slots,
    )
