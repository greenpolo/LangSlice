"""LangSlice's registration engines and the calls a script makes.

:func:`register` runs registration in five stages (:mod:`.registration`) over sections and
candidate planes: the fixed image (``section.image(name)``), the moving image
(``job.atlas.reslice(plane, image=...)``), optional preprocessing, the method's
``register(fixed, moving, ...)``, and the registration it gives the section
(``section.registration_from(result, plane)``).
Nothing is preprocessed unless asked: :class:`StainPreprocessing` and
:class:`StalignPreprocessing` chain the single steps (:mod:`.stain`).

A method is any object with ``register``. LangSlice's own:

- :class:`ElastixAffineRegistration`, :class:`ElastixBSplineRegistration`: Elastix's affine
  (or similarity or rigid) and B-spline, on the CPU.
- :class:`FireantsAffineRegistration`, :class:`FireantsSyNRegistration`,
  :class:`FireantsGreedyRegistration`: FireANTs' affine, SyN and Greedy, on the GPU when
  there is one.
- :class:`LDDMMRegistration`: STalign's LDDMM, on a 2-D moving image or a 3-D atlas volume.
- :class:`StackLDDMMRegistration`: emlddmm's slice-matching fit of a 3-D atlas volume to a
  stack of sections.

:func:`planes_near` makes candidate planes about each section's own and
:func:`matched_fraction` scores registrations at them: a plane search with any method.
:func:`estimate` says what a :func:`register` call would cost before it runs (a short trial of
the method); :func:`register` says it before every call and refuses one estimated at more than
an hour unless it runs inside :func:`allow_long_fits`.

The other engines are one call each, registrations back, nothing written: :func:`spomialign`,
:func:`stalign`, :func:`stalign_3d`, :func:`stalign_plane`, :func:`emlddmm`,
:func:`emlddmm_plane` and :func:`deepslice`; :func:`spomialign_matches` is SPOmiAlign's
matching alone, matches back for any fit. :mod:`.stackfit` holds torch pieces for fitting a
whole stack at once. :func:`deepslice` runs the ``deepslice`` package (DeepSlice 1.3.1).
"""

from __future__ import annotations

from langslice.core.atlas.planes import SlicePlane
from langslice.core.geometry.registration import RegistrationInputs, RegistrationResult
from langslice.engines.deepslice_fit.api import deepslice
from langslice.engines.elastix import (
    ElastixAffineRegistration,
    ElastixBSplineRegistration,
)
from langslice.engines.emlddmm_fit.api import emlddmm, emlddmm_plane
from langslice.engines.estimates import FitEstimate, allow_long_fits
from langslice.engines.fireants import (
    FireantsAffineRegistration,
    FireantsGreedyRegistration,
    FireantsSyNRegistration,
)
from langslice.engines.lddmm.engine import LDDMMRegistration
from langslice.engines.lddmm.stack import StackLDDMMRegistration
from langslice.engines.registration import estimate, matched_fraction, planes_near, register
from langslice.engines.spomialign_fit.api import spomialign, spomialign_matches
from langslice.engines.stain import (
    AreaAverage,
    EdgeChannel,
    FootprintMasks,
    MaskMovingImage,
    ResampleToSpacing,
    RescaleMovingIntensity,
    SlideTissueLevels,
    SquaredDeviationChannel,
    StainPreprocessing,
    StalignPreprocessing,
    WindowFixedIntensity,
)
from langslice.engines.stalign_fit.api import stalign, stalign_3d, stalign_plane
from langslice.engines.stalign_fit.mixture import StalignMixture
from langslice.job.registration import Registration, Registrations

__all__ = [
    "ElastixAffineRegistration",
    "ElastixBSplineRegistration",
    "FireantsAffineRegistration",
    "FireantsGreedyRegistration",
    "FireantsSyNRegistration",
    "FitEstimate",
    "LDDMMRegistration",
    "Registration",
    "Registrations",
    "RegistrationInputs",
    "RegistrationResult",
    "SlicePlane",
    "StackLDDMMRegistration",
    "EdgeChannel",
    "FootprintMasks",
    "MaskMovingImage",
    "ResampleToSpacing",
    "RescaleMovingIntensity",
    "WindowFixedIntensity",
    "StainPreprocessing",
    "AreaAverage",
    "SlideTissueLevels",
    "SquaredDeviationChannel",
    "StalignMixture",
    "StalignPreprocessing",
    "allow_long_fits",
    "deepslice",
    "emlddmm",
    "emlddmm_plane",
    "estimate",
    "matched_fraction",
    "planes_near",
    "register",
    "spomialign",
    "spomialign_matches",
    "stalign",
    "stalign_3d",
    "stalign_plane",
]
