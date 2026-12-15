"""The picture-size limits of the model a run talks to: :func:`image_limit` (one image's long
edge and patch budget for its model lane) and :func:`view_edge_limit` (the largest picture
the agent may ask ``look`` for).
"""

from __future__ import annotations

from langslice.core.pictures.opening import (
    DEFAULT_IMAGE_LIMIT,
    IMAGE_LIMITS,
    VIEW_EDGES,
)
from langslice.providers.table import canonical_provider


def image_limit(model: str) -> tuple[int, int]:
    """``(long edge, patch budget)`` of one image for *model*'s lane."""
    return IMAGE_LIMITS.get(_provider(model), DEFAULT_IMAGE_LIMIT)


def _provider(model: str) -> str:
    return canonical_provider(model.split("/", 1)[0]) if "/" in model else ""


def view_edge_limit(model: str) -> int:
    """Largest picture the agent may ask for per call (``look``'s ``resolution``): the model
    lane's largest image edge. On the OpenAI lanes a near-square picture past ~1600 px still
    meets the patch budget, which shrinks it; a Claude lane takes :data:`VIEW_EDGES`.
    """
    return VIEW_EDGES.get(_provider(model), image_limit(model)[0])
