"""LangSlice: register histology sections to BrainGlobe atlases.

Start here. The library a script uses, one import path, nothing of the agent
framework loaded::

    import langslice

    job = langslice.open_job("/data/brain1")   # a job folder, or its images
    help(job)                                   # every tool of this job
    job.status()                                # a tool, as a method
    reply = job.look(mode="overlay", sections=["s01.tif"])
    reply.pictures[0].path                      # a picture's file

Where everything is:

- ``help(job)``: the job's things and its tools. The things, for a method of
  your own: ``job.atlas`` (planes through the atlas at any depths and angles,
  regions by name, its volumes), ``job.sections`` and ``job.section(name)``
  (a section's facts, images, fit grid, atlas plane and points, and the
  proposals it makes: a transform, a deformation or a position of your own,
  not written), ``job.write`` (proposals written as one write) and
  ``job.pictures`` (several pictures on one sheet, a picture saved). The
  tools, grouped, each a method with the agent tool's
  name and arguments (``help(job.look)``). The handle's own methods:
  ``close``, ``section_maps``, ``export`` (ABBA, QuickNII, VisuAlign,
  DMC-BrainMap, the maps, ``registration.json``).
- ``help(job.context)``: the rest a method of your own uses, in its parts:
  ``exchange`` (an outside engine's ITK files, a registration file made
  elsewhere) and ``writes`` (a section image, a layer or damage marks of
  your own).
- :func:`open_job`, :func:`create_job` (:mod:`langslice.verbs.handle`):
  open a job, or make one from a folder of sections.
- the types these give back (``langslice.Section``, ``langslice.Proposal``,
  ``langslice.Layer``, ``langslice.SectionMask`` ...), the helpers a script
  takes from the library (``langslice.gpu_turn``, ``langslice.map_folds``,
  ``langslice.retried_on_oom`` ...) and the refusal a call raises
  (``langslice.RefusedError``, ``langslice.RefusalCode``).
- The job folder's ``AGENTS.md``: its files (``state.json`` is the truth,
  the rest is derived) and its coordinates.

Each name is loaded on first use, so ``import langslice`` stays light:
``langslice.engines`` is there without an import of its own, and
``langslice.Proposals`` reads a saved batch. The names in :data:`LIBRARY` are
there too.
``docs/developers/library.md`` is the scripting guide.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.2.1"
__all__ = [
    "Proposals",
    "__version__",
    "create_job",
    "open_job",
]

if TYPE_CHECKING:
    from langslice.job.proposals import Proposals as Proposals
    from langslice.verbs.handle import create_job as create_job
    from langslice.verbs.handle import open_job as open_job

_PUBLIC = {
    "open_job": ("langslice.verbs.handle", "open_job"),
    "create_job": ("langslice.verbs.handle", "create_job"),
    "Proposals": ("langslice.job.proposals", "Proposals"),
}
LIBRARY: dict[str, str] = {
    "AffineTransform": "langslice.core.geometry.transforms",
    "AffineView": "langslice.job.section",
    "Atlas": "langslice.job.atlas",
    "AtlasMask": "langslice.job.masks",
    "AtlasPlanes": "langslice.core.atlas.planes",
    "CompositeTransform": "langslice.core.geometry.transforms",
    "DisplacementField": "langslice.core.geometry.transforms",
    "ENGINE_FAILURES": "langslice.core.failures",
    "EdgeChannel": "langslice.engines",
    "ElastixAffineRegistration": "langslice.engines",
    "ElastixBSplineRegistration": "langslice.engines",
    "FireantsAffineRegistration": "langslice.engines",
    "FireantsGreedyRegistration": "langslice.engines",
    "FireantsSyNRegistration": "langslice.engines",
    "FitFrame": "langslice.job.section",
    "FootprintMasks": "langslice.engines",
    "LDDMMRegistration": "langslice.engines",
    "Image": "langslice.core.geometry.image",
    "Layer": "langslice.core.pictures.section_layers",
    "LayerRef": "langslice.job.section",
    "MaskMovingImage": "langslice.engines",
    "Picture": "langslice.job.picture",
    "Proposal": "langslice.job.proposal",
    "RefusalCode": "langslice.core.refusal",
    "RefusedError": "langslice.core.refusal",
    "RegionCoverage": "langslice.job.masks",
    "RegionSet": "langslice.core.atlas.regions",
    "RegistrationInputs": "langslice.core.geometry.registration",
    "RegistrationResult": "langslice.core.geometry.registration",
    "Regrid": "langslice.engines",
    "RescaleMovingIntensity": "langslice.engines",
    "Section": "langslice.job.section",
    "SectionMask": "langslice.job.masks",
    "SectionRaster": "langslice.job.section",
    "SlicePlane": "langslice.core.atlas.planes",
    "StackLDDMMRegistration": "langslice.engines",
    "StainPreparation": "langslice.engines",
    "StalignPreparation": "langslice.engines",
    "StalignSorting": "langslice.engines",
    "SlideTissueLevels": "langslice.engines",
    "AreaAverage": "langslice.engines",
    "SquaredDeviationChannel": "langslice.engines",
    "ToolContext": "langslice.job.context",
    "WindowFixedIntensity": "langslice.engines",
    "WriteResult": "langslice.job.writes",
    "flag_words": "langslice.core.stack.record_store",
    "gpu_turn": "langslice.runtime.slots",
    "map_folds": "langslice.core.stack.deformable_record",
    "pieces_deformation": "langslice.job.masks",
    "region_coverage": "langslice.job.masks",
    "register": "langslice.engines",
    "planes_near": "langslice.engines",
    "matched_fraction": "langslice.engines",
    "resample": "langslice.core.geometry.transforms",
    "retried_on_oom": "langslice.runtime.slots",
}
"""The names ``langslice.<name>`` loads on first use, each with its module."""

_MODULES = ("engines",)


def __getattr__(name: str) -> Any:
    if name in _PUBLIC:
        import importlib

        module, attribute = _PUBLIC[name]
        value = getattr(importlib.import_module(module), attribute)
        globals()[name] = value
        return value
    if name in LIBRARY:
        import importlib

        value = getattr(importlib.import_module(LIBRARY[name]), name)
        globals()[name] = value
        return value
    if name in _MODULES:
        import importlib

        module = importlib.import_module(f"langslice.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module 'langslice' has no attribute {name!r}")
