"""A section's deformation as LangSlice stores it, and how a field or a map becomes one.

The canonical per-section record (:mod:`.record`: the field, its inverse,
labels and diagnostics, saved as OME-Zarr by :mod:`.ome_warp`), the placed
atlas plane it is measured on (:mod:`.geometry`), the fields' arithmetic
(:mod:`.fields`), the pictures and points drawn through it (:mod:`.render`),
the masks a fit leaves out (:mod:`.masks`), the settings a fit is asked with
(:mod:`.settings`) and the record an engine's field, a landmark mesh or a
map made elsewhere becomes (:mod:`.building`). The engines that fit one are
:mod:`langslice.engines`.
"""
