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
  not written), ``job.write`` (proposals written as one undo step) and
  ``job.pictures`` (several pictures on one sheet, a picture saved). The
  tools, grouped, each a method with the agent tool's
  name and arguments (``help(job.look)``). The handle's own methods:
  ``wait``, ``close``, ``section_maps``, ``export_stack``, ``export_abba``,
  ``export_dmc_brainmap``.
- ``help(job.context)``: the rest a method of your own uses, in its parts:
  ``exchange`` (an outside engine's ITK files, a registration file made
  elsewhere) and ``writes`` (a section image, a layer or damage marks of
  your own).
- :func:`open_job`, :func:`create_job` (:mod:`langslice.doors.library.handle`):
  open a job, or make one from a folder of sections.
- :mod:`langslice.similarity`: ``mutual_information``, ``correlation_ratio``
  and ``overlap`` on numpy arrays or torch tensors, batched, with masks. A
  score may rank candidates to look at; the picture decides.
- :mod:`langslice.plugin_api`: the types these give back, and how to add a
  tool of your own to a job.
- The job folder's ``AGENTS.md``: its files (``state.json`` is the truth,
  the rest is derived) and its coordinates.

Each name is loaded on first use, so ``import langslice`` stays light.
``docs/developers/library.md`` is the scripting guide.
"""

from __future__ import annotations

import logging as _logging
from typing import TYPE_CHECKING, Any

__version__ = "0.2.1"
__all__ = [
    "__version__",
    "create_job",
    "open_job",
]

if TYPE_CHECKING:
    from langslice.doors.library.handle import create_job as create_job
    from langslice.doors.library.handle import open_job as open_job

_PUBLIC = {
    "open_job": ("langslice.doors.library.handle", "open_job"),
    "create_job": ("langslice.doors.library.handle", "create_job"),
}


def __getattr__(name: str) -> Any:
    if name in _PUBLIC:
        import importlib

        module, attribute = _PUBLIC[name]
        value = getattr(importlib.import_module(module), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'langslice' has no attribute {name!r}")


class _GeminiNonTextPartsFilter(_logging.Filter):
    def filter(self, record: _logging.LogRecord) -> bool:
        return "non-text parts in the response" not in record.getMessage()


_logging.getLogger("google_genai.types").addFilter(_GeminiNonTextPartsFilter())
