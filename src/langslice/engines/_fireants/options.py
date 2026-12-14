"""FireANTs' choices a script names and whether the engine can run here.

:data:`METRICS`, :data:`DETAILS` and :data:`METHODS` are the values
``langslice.engines.fireants`` takes; :func:`engine_ready` and
:func:`refuse_without_engine` check that torch and FireANTs import.
"""

from __future__ import annotations

import logging

from langslice.core.refusal import RefusalCode, RefusedError

logger = logging.getLogger(__name__)


METRICS = ("mutual_information", "local_correlation")
DETAILS = ("coarse", "standard", "fine")
METHODS = ("syn", "greedy")


DEFORMABLE_ENGINE_UNIMPORTABLE = (
    "The deformable engine cannot run on this host: torch and fireants must both "
    "import. They are LangSlice's dependencies: reinstall LangSlice "
    "(its pyproject.toml pins the FireANTs build)"
)


def engine_ready() -> bool:
    """Whether the deformable engine (FireANTs on torch) imports here
    (``ENGINE_UNAVAILABLE`` when not)."""
    from langslice.engines._fireants.engine import import_fireants

    try:
        import_fireants()
    except Exception:
        logger.warning("FireANTs does not import", exc_info=True)
        return False
    return True


def refuse_without_engine() -> None:
    """Refuse ``ENGINE_UNAVAILABLE`` (nothing done) when the deformable engine does
    not import."""
    if not engine_ready():
        raise RefusedError(
            RefusalCode.ENGINE_UNAVAILABLE,
            message=DEFORMABLE_ENGINE_UNIMPORTABLE
            + ". Use another method, or ask the user to install it.",
        )
