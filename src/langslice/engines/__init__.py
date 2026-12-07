"""In-tree engines: DeepSlice, STalign, SPOmiAlign, emlddmm.

Each engine is a package whose ``plugin.py`` is the adapter: it binds the
engine's tools to their handlers and runs them in LangSlice's process. The
engines are first-party code, one layer above the plugin machinery
(:mod:`langslice.plugins`), whose tool-plugin API they use. Their tools are
tools of every job and are declared once, as rows of the tool table
(:data:`langslice.job.settings.tool_table.TOOLS`; the engines' own
:class:`~langslice.core.plugins.ToolSpec` is built from the row), which
names each engine by its reference
(:data:`langslice.job.settings.tool_table.ENGINES`); no job names them::

    langslice.engines._deepslice.plugin:tools
    langslice.engines._stalign.plugin:tools
    langslice.engines._spomialign.plugin:tools
    langslice.engines._emlddmm.plugin:tools

An engine is loaded for a run that has one of its tools;
``deepslice_place`` starts off and a job's ``enabled`` switches it on. All
four run in LangSlice's own process, each method imported only when a call
runs: DeepSlice (``deepslice_place``, mouse coronal jobs), the part the tool
uses vendored beside its adapter with its ``LICENSE`` (DeepSlice 1.2.8 under
the MIT licence, on TensorFlow);
SPOmiAlign on RoMa (``romatch``); STalign (GPL-3.0) and emlddmm (Apache-2.0)
vendored whole as ``langslice._vendor.stalign`` and
``langslice._vendor.emlddmm``, on torch. Every one of these packages is a
dependency of LangSlice; an engine that fails to import is a failed call
(``FIT_FAILED``), never a failure at load time.

The engines a script calls are functions here, returning proposals over
several sections and candidate planes without writing
(:mod:`langslice.engines.fits`): :func:`elastix`, :func:`fireants`,
:func:`spomialign`, :func:`stalign`, :func:`emlddmm` and :func:`deepslice`.
"""

from langslice.engines.fits import deepslice, elastix, emlddmm, fireants, spomialign, stalign

__all__ = ["deepslice", "elastix", "emlddmm", "fireants", "spomialign", "stalign"]
