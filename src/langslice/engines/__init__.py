"""LangSlice's registration engines, one package each, and the calls a script makes.

Registration is five public stages (:mod:`.registration`): the fixed image
(``section.image(name)``), the moving image (``job.atlas.reslice(plane,
image=...)``), the caller's preprocessing (none by default; the steps
:class:`ResampleToSpacing`, :class:`RescaleMovingIntensity`, :class:`MaskMovingImage`,
:class:`FootprintMasks`, :class:`WindowFixedIntensity` and
:class:`EdgeChannel`, each usable alone, and :class:`StainPreprocessing`,
LangSlice's stain-fit preparation, those six in order; STalign's
:class:`SlideTissueLevels`, :class:`AreaAverage` and
:class:`SquaredDeviationChannel`, and :class:`StalignPreprocessing`, the
preparation :func:`stalign` runs), the fit
(``method.register(fixed, moving, ...)``, a
:class:`~langslice.core.geometry.registration.RegistrationResult`) and the
proposal (``section.proposal_from(result, plane)``). :func:`register` orders
them over sections and candidate planes. A method is any object with
``register``; LangSlice's own:

- :class:`ElastixAffineRegistration`, :class:`ElastixBSplineRegistration`:
  Elastix's affine (or similarity or rigid) and B-spline, on the CPU;
- :class:`FireantsAffineRegistration`, :class:`FireantsSyNRegistration`,
  :class:`FireantsGreedyRegistration`: FireANTs' affine, SyN and Greedy, on
  the GPU when there is one;
- :class:`LDDMMRegistration`: STalign's LDDMM on :mod:`.stackfit`'s
  velocity field (a 2-D moving image, or a 3-D atlas volume fitted to a
  section as STalign's 3-D-to-slice fit), its result a
  ``stackfit.VelocityTransform``.
- :class:`StackLDDMMRegistration`: emlddmm's slice-matching fit of a 3-D
  atlas volume to a stack of sections (one 3-D affine, a rigid motion per
  slice, one 3-D velocity field), on the same pieces.

:func:`planes_near` makes candidate planes about each section's own
(``register(..., at=planes_near)``) and :func:`matched_fraction` scores
the proposals at them (``Proposals.best_per_section``): a plane search with
any method.

The other engines are one call each over sections, proposals back, nothing
written: :func:`spomialign` (SPOmiAlign's feature-matched transform or warp,
RoMa), :func:`stalign`, :func:`stalign_3d`, :func:`stalign_plane` (STalign's
LDDMM, its 3-D-to-slice fit and its plane search), :func:`emlddmm`,
:func:`emlddmm_plane` (emlddmm's joint 3-D warp of the stack, with the plane
free) and :func:`deepslice` (DeepSlice's positions, angles and in-plane
transforms). :mod:`.stackfit` holds the pieces for fitting a whole stack at
once in torch. :class:`Proposal` and :class:`Proposals`, what every call
here returns, are imported from here too.

Every engine runs in LangSlice's own process or its engine service
(:mod:`langslice.runtime.executor`), each library imported when a call runs; STalign's and
emlddmm's methods run on LangSlice's own LDDMM (:class:`LDDMMRegistration`,
:class:`StackLDDMMRegistration`), DeepSlice 1.2.8's inference is ported beside its adapter
with its MIT ``LICENSE``.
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
from langslice.engines.fireants import (
    FireantsAffineRegistration,
    FireantsGreedyRegistration,
    FireantsSyNRegistration,
)
from langslice.engines.lddmm.engine import LDDMMRegistration
from langslice.engines.lddmm.stack import StackLDDMMRegistration
from langslice.engines.registration import matched_fraction, planes_near, register
from langslice.engines.spomialign_fit.api import spomialign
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
from langslice.job.proposal import Proposal
from langslice.job.proposals import Proposals

__all__ = [
    "ElastixAffineRegistration",
    "ElastixBSplineRegistration",
    "FireantsAffineRegistration",
    "FireantsGreedyRegistration",
    "FireantsSyNRegistration",
    "LDDMMRegistration",
    "Proposal",
    "Proposals",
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
    "deepslice",
    "emlddmm",
    "emlddmm_plane",
    "matched_fraction",
    "planes_near",
    "register",
    "spomialign",
    "stalign",
    "stalign_3d",
    "stalign_plane",
]
