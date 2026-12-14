"""The tool plugin API: what a plugin module imports (``docs/developers/plugins.md``).

A plugin adds tools to a job's toolbox. It declares each tool with a
:class:`ToolSpec` (a stub whose signature, and docstring or ``description``,
are the tool's declaration, a handler, and what the tool reads and writes) and returns them
from a factory function; the handler gets a :class:`ToolContext` to read the
job and to write through; a handler refuses a call with :class:`RefusedError`
and a :class:`RefusalCode` (or a code of its own). Only the names here are
the API; ``PLUGIN_API_VERSION`` changes when they do incompatibly.
"""

from __future__ import annotations

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.regions import RegionSet
from langslice.core.failures import ENGINE_FAILURES
from langslice.core.fits.deformable.record import map_folds
from langslice.core.fits.deformation import flag_words
from langslice.core.plugins import (
    PLUGIN_API_VERSION,
    Layer,
    PluginError,
    RefusedError,
    ToolResult,
    ToolSpec,
)
from langslice.core.refusal import RefusalCode
from langslice.job.settings.tools_on import ToolsOn
from langslice.library.atlas import Atlas
from langslice.library.context import ToolContext
from langslice.library.masks import (
    AtlasMask,
    RegionCoverage,
    SectionMask,
    pieces_deformation,
    region_coverage,
)
from langslice.library.picture import Picture
from langslice.library.proposal import Proposal
from langslice.library.section import AffineView, FitFrame, LayerRef, Section, SectionRaster
from langslice.library.writes import WriteResult
from langslice.runtime.gpu import gpu_turn, retried_on_oom
from langslice.runtime.machine import map_sections

__all__ = [
    "AffineView",
    "Atlas",
    "AtlasMask",
    "AtlasPlanes",
    "ENGINE_FAILURES",
    "FitFrame",
    "flag_words",
    "map_folds",
    "gpu_turn",
    "Layer",
    "LayerRef",
    "map_sections",
    "Picture",
    "PLUGIN_API_VERSION",
    "PluginError",
    "Proposal",
    "RefusalCode",
    "RefusedError",
    "RegionSet",
    "pieces_deformation",
    "region_coverage",
    "retried_on_oom",
    "Section",
    "RegionCoverage",
    "SectionMask",
    "SectionRaster",
    "ToolContext",
    "ToolResult",
    "ToolsOn",
    "ToolSpec",
    "WriteResult",
]
