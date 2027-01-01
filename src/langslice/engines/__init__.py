"""LangSlice's registration engines, each one call that gives registrations and writes nothing.

:func:`register` runs a method (:class:`ElastixAffineRegistration`,
:class:`ElastixBSplineRegistration`, :class:`FireantsSyNRegistration` or any object with
``register``) over sections, each at its own plane, with :class:`FitTerms` (an edge pull,
atlas far from the tissue left out, landmarks) added to any of them; :func:`spomialign` and :func:`deepslice`
(the ``deepslice`` package) are calls of their own. ``help(langslice.engines.<name>)`` gives
one call's arguments.
"""

from __future__ import annotations

from langslice.engines.deepslice_fit import deepslice
from langslice.engines.elastix import ElastixAffineRegistration, ElastixBSplineRegistration
from langslice.engines.fireants import FireantsSyNRegistration
from langslice.engines.registration import FitTerms, register
from langslice.engines.spomialign_fit.api import spomialign
from langslice.job.registration import Registration as Registration
from langslice.job.registration import Registrations as Registrations

__all__ = [
    "ElastixAffineRegistration",
    "ElastixBSplineRegistration",
    "FireantsSyNRegistration",
    "FitTerms",
    "deepslice",
    "register",
    "spomialign",
]
