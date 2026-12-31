"""LangSlice's registration engines and the calls a script makes.

:func:`register` runs registration in five stages (:mod:`.registration`) over sections, each
at its own plane: the fixed image (``section.image(name)``), the moving image
(``job.atlas.reslice(plane, image=...)``), optional preprocessing, the method's
``register(fixed, moving, ...)``, and the registration it gives the section
(``section.registration_from(result, plane)``).
Nothing is preprocessed unless asked: :mod:`.stain` holds the steps (``ResampleToSpacing``,
``EdgeChannel``).

A method is any object with ``register``. LangSlice's own:

- :class:`ElastixAffineRegistration`, :class:`ElastixBSplineRegistration`: Elastix's affine
  (or similarity or rigid) and B-spline, on the CPU.
- :class:`FireantsSyNRegistration`: FireANTs' SyN, on the GPU when there is one.

:func:`matched_fraction` scores a registration (the share of the section image's variance the
atlas image explains under it).
:func:`estimate` says what a :func:`register` call would cost before it runs (a short trial of
the method); :func:`register` says it before every call, with a warning for one estimated at
more than an hour.

The other engines are one call each, registrations back, nothing written: :func:`spomialign` and
:func:`deepslice`; :func:`spomialign_matches` is SPOmiAlign's matching alone, matches back
for any fit. :func:`deepslice` runs the ``deepslice`` package (DeepSlice 1.3.1).
``help(langslice.engines.<name>)`` gives one call's arguments.
"""

from __future__ import annotations

from langslice.core.geometry.registration import RegistrationResult
from langslice.engines.deepslice_fit.api import deepslice
from langslice.engines.elastix import (
    ElastixAffineRegistration,
    ElastixBSplineRegistration,
)
from langslice.engines.fireants import FireantsSyNRegistration
from langslice.engines.registration import estimate, matched_fraction, register
from langslice.engines.spomialign_fit.api import spomialign, spomialign_matches
from langslice.job.registration import Registration as Registration
from langslice.job.registration import Registrations as Registrations

__all__ = [
    "ElastixAffineRegistration",
    "ElastixBSplineRegistration",
    "FireantsSyNRegistration",
    "RegistrationResult",
    "deepslice",
    "estimate",
    "matched_fraction",
    "register",
    "spomialign",
    "spomialign_matches",
]
