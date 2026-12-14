"""LangSlice's registration engines, one package each, and the calls a script makes.

A script calls an engine on sections and gets
:class:`~langslice.library.proposals.Proposals` back, nothing written
(``job.write`` writes what it keeps; a candidate that failed is in
``.failed`` with the refusal that says why):

- :func:`elastix`: the Elastix affine (or a similarity or rigid one, any
  parameter of its map open), at each section's plane or at candidate planes;
- :func:`elastix_warp`: Elastix's B-spline deformation;
- :func:`fireants`: FireANTs SyN (or Greedy) deformations;
- :func:`fireants_affine`: FireANTs' affine, at each section's plane or at
  candidate planes;
- :func:`spomialign`: SPOmiAlign's feature-matched transform or warp (RoMa);
- :func:`stalign`: STalign's LDDMM deformations;
- :func:`stalign_3d`: STalign's 3-D-to-slice fit, the plane and a deformation
  together;
- :func:`stalign_plane`: STalign's plane search, each section's position and
  cutting angles;
- :func:`emlddmm`: emlddmm's joint 3-D warp of the stack;
- :func:`emlddmm_plane`: emlddmm's stack fit with the plane free, the stack's
  cutting angles and each section's position;
- :func:`deepslice`: DeepSlice's positions, angles and in-plane transforms;
- :func:`custom`: an engine of your own (a function of a
  :class:`~langslice.engines._shared.pair.FitPair` that returns a field or
  an affine) on the inputs LangSlice prepares, its result a proposal.

:mod:`.stackfit` holds the pieces for fitting a whole stack at once in torch.
:class:`Proposal` and :class:`Proposals`, what every call here returns, are
imported from here too (`from langslice.engines import Proposals`).

Each engine's package holds all of it: the fit and the call above
(``api``); the landmark triangulation (``_landmarks``) also holds the
agent's landmark tools. What they share is ``_shared``:
the stain fit's inputs (``stain``), candidate planes and masks
(``candidates``), the regions a fit is restricted to (``regions``) and the
blocks of the deformation engines. Every engine runs in LangSlice's own process
or its engine service (:mod:`langslice.runtime.executor`), each library
imported when a call runs; STalign (GPL-3.0) and emlddmm (Apache-2.0) are
vendored as published in :mod:`langslice._vendor`, DeepSlice 1.2.8's
inference is ported beside its adapter with its MIT ``LICENSE``.
"""

from __future__ import annotations

from langslice.engines._custom.api import custom
from langslice.engines._deepslice.api import deepslice
from langslice.engines._elastix.api import elastix
from langslice.engines._elastix.bspline import bspline_solver, elastix_warp
from langslice.engines._emlddmm.api import emlddmm, emlddmm_plane
from langslice.engines._fireants.api import fireants, fireants_affine
from langslice.engines._shared.pair import FitPair
from langslice.engines._spomialign.api import spomialign
from langslice.engines._stalign.api import stalign, stalign_3d, stalign_plane
from langslice.library.proposal import Proposal
from langslice.library.proposals import Proposals

__all__ = [
    "FitPair",
    "Proposal",
    "Proposals",
    "bspline_solver",
    "custom",
    "deepslice",
    "elastix",
    "elastix_warp",
    "emlddmm",
    "emlddmm_plane",
    "fireants",
    "fireants_affine",
    "spomialign",
    "stalign",
    "stalign_3d",
    "stalign_plane",
]
