"""LangSlice: register histology sections to BrainGlobe atlases.

``job = langslice.open_job(folder)`` (or :func:`create_job` from a folder of sections) opens a
job; ``help(job)`` lists its tools, each a method answering a typed reply, and its things:
``job.atlas``, ``job.sections``, ``job.section(name)`` (whose registrations ``job.write``
writes), ``job.pictures``. ``langslice.register`` fits sections with an engine
(``langslice.engines``); ``langslice.Registrations.load`` reads saved registrations back. The
other names a script takes from here (masks, pieces, ``gpu_turn``) are in :data:`LIBRARY`,
each loaded on first use. A refused call raises ``langslice.RefusedError``. The job folder's
``AGENTS.md`` describes its files and coordinates.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING


def _openblas_on_one_thread() -> None:
    """Run OpenBLAS on one thread here and in children unless ``OPENBLAS_NUM_THREADS`` is set:
    on Windows OpenBLAS 0.3.30-0.3.31 crashes when several Python threads run it at once. A
    library already loaded is limited from this, the importing thread, where it holds for all."""
    if "OPENBLAS_NUM_THREADS" in os.environ:
        return
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if "numpy" in sys.modules or "scipy" in sys.modules:
        from threadpoolctl import ThreadpoolController

        ThreadpoolController().select(internal_api="openblas").limit(limits=1)


_openblas_on_one_thread()

__version__ = "0.3.0"
__all__ = ["Registrations", "__version__", "create_job", "open_job"]

if TYPE_CHECKING:
    from langslice import engines as engines
    from langslice.core.atlas.planes import SlicePlane as SlicePlane
    from langslice.core.geometry.image import Image as Image
    from langslice.core.geometry.registration import Landmarks as Landmarks
    from langslice.core.geometry.registration import RegistrationResult as RegistrationResult
    from langslice.core.geometry.transforms import AffineTransform as AffineTransform
    from langslice.core.refusal import RefusedError as RefusedError
    from langslice.engines import ElastixAffineRegistration as ElastixAffineRegistration
    from langslice.engines import ElastixBSplineRegistration as ElastixBSplineRegistration
    from langslice.engines import FireantsSyNRegistration as FireantsSyNRegistration
    from langslice.engines import FitTerms as FitTerms
    from langslice.engines import register as register
    from langslice.job.masks import damage_mask as damage_mask
    from langslice.job.masks import dilate as dilate
    from langslice.job.masks import pieces as pieces
    from langslice.job.masks import pieces_deformation as pieces_deformation
    from langslice.job.registration import Registration as Registration
    from langslice.job.registration import Registrations as Registrations
    from langslice.runtime.slots import gpu_turn as gpu_turn
    from langslice.verbs.handle import create_job as create_job
    from langslice.verbs.handle import open_job as open_job

LIBRARY: dict[str, str] = {
    "open_job": "langslice.verbs.handle",
    "create_job": "langslice.verbs.handle",
    "Registrations": "langslice.job.registration",
    "register": "langslice.engines",
    "ElastixAffineRegistration": "langslice.engines",
    "ElastixBSplineRegistration": "langslice.engines",
    "FireantsSyNRegistration": "langslice.engines",
    "FitTerms": "langslice.engines",
    "gpu_turn": "langslice.runtime.slots",
    "Image": "langslice.core.geometry.image",
    "SlicePlane": "langslice.core.atlas.planes",
    "AffineTransform": "langslice.core.geometry.transforms",
    "RegistrationResult": "langslice.core.geometry.registration",
    "Landmarks": "langslice.core.geometry.registration",
    "Registration": "langslice.job.registration",
    "RefusedError": "langslice.core.refusal",
    "damage_mask": "langslice.job.masks",
    "dilate": "langslice.job.masks",
    "pieces": "langslice.job.masks",
    "pieces_deformation": "langslice.job.masks",
}
"""The names ``langslice.<name>`` loads on first use, each with its module."""


def __getattr__(name: str) -> object:
    import importlib

    if name == "engines":
        value = importlib.import_module("langslice.engines")
    elif name in LIBRARY:
        value = getattr(importlib.import_module(LIBRARY[name]), name)
    else:
        raise AttributeError(f"module 'langslice' has no attribute {name!r}")
    globals()[name] = value
    return value
