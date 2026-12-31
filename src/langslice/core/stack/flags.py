"""The flags a fit carries: what about its result a reader should check.

A flag is not a refusal: the fit is written, its write's row says ``flagged`` with the codes
in a line, and the record keeps the numbers behind each. A member's value never changes.
"""

from __future__ import annotations

from langslice.core.refusal import TextEnum


class FitFlag(TextEnum):
    """Every flag code of a fit, once, with its meaning."""

    DISPLACEMENT_OUTSIZED = "DISPLACEMENT_OUTSIZED"
    FOLDS = "FOLDS"
    REGION_FOLDED = "REGION_FOLDED"
    REGION_VANISHED = "REGION_VANISHED"
