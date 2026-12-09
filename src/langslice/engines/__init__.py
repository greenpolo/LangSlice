"""LangSlice's registration engines, one package each, and the calls a script makes.

A script calls an engine on sections and gets
:class:`~langslice.library.proposals.Proposals` back, nothing written
(``job.write`` writes what it keeps; a candidate that failed is in
``.failed`` with the refusal that says why):

- :func:`elastix`: the Elastix affine, at each section's plane or at
  candidate planes;
- :func:`fireants`: FireANTs SyN deformations;
- :func:`spomialign`: SPOmiAlign's feature-matched transform or warp (RoMa);
- :func:`stalign`: STalign's LDDMM deformations;
- :func:`emlddmm`: emlddmm's joint 3-D warp of the stack;
- :func:`deepslice`: DeepSlice's positions, angles and in-plane transforms.

:mod:`.stackfit` holds the pieces for fitting a whole stack at once in torch.

Each engine's package holds all of it: the fit, the call above (``api``) and
the agent's tool, ``tool`` for the Elastix affine, FireANTs SyN and the
landmark triangulation (``_landmarks``), ``plugin`` for the others, which
declare their tools through the plugin API. What they share is ``_shared``:
the stain fit's inputs (``stain``), candidate planes and masks
(``candidates``), the regions a fit is restricted to (``regions``) and the
blocks of the plugin engines. Every engine runs in LangSlice's own process
or its engine service (:mod:`langslice.runtime.service`), each library
imported when a call runs; STalign (GPL-3.0) and emlddmm (Apache-2.0) are
vendored as published in :mod:`langslice._vendor`, DeepSlice 1.2.8's
inference is ported beside its adapter with its MIT ``LICENSE``.
"""

from __future__ import annotations

from langslice.engines._deepslice.api import deepslice
from langslice.engines._elastix.api import elastix
from langslice.engines._emlddmm.api import emlddmm
from langslice.engines._fireants.api import fireants
from langslice.engines._spomialign.api import spomialign
from langslice.engines._stalign.api import stalign

__all__ = ["deepslice", "elastix", "emlddmm", "fireants", "spomialign", "stalign"]
