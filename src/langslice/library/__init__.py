"""The scripting library: what a script works with.

A script opens a job (``langslice.open_job``) and reads it through these
objects: :mod:`.atlas` (``job.atlas``: planes, regions, volumes),
:mod:`.section` (``job.section(name)``: a section's facts, frames and
rasters), :mod:`.masks`, :mod:`.picture` and :mod:`.pictures`; it makes
changes as proposals (:mod:`.proposal`, batched in :mod:`.proposals`) and writes them
through :mod:`.writes`. A script gets the same objects through its
:class:`~langslice.library.context.ToolContext`. The names a script imports
are listed in :data:`langslice.LIBRARY`.
"""
