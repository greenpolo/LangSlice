"""The job layer: one job folder per stack, next to its images.

``<images>/langslice/`` holds everything LangSlice writes for a stack
(:mod:`langslice.job.folder.layout`): ``job.json`` (settings and the folder's
format version), the state checkpoint, the section histories and undo steps
(:mod:`langslice.job.steps.history`), the per-section folders, the pictures
the model was shown with their layers (:mod:`langslice.job.pictures`), the
exports (:mod:`langslice.job.exports`: QuickNII and VisuAlign, ABBA,
DMC-BrainMap and ``registration.json``) and logs. Saved jobs are found by id
through a small index (:mod:`langslice.job.folder.index`). The
:class:`~langslice.job.job.Job` (:mod:`langslice.job.job`) owns the state,
undo, the checkpoint (:mod:`langslice.job.state_file`) and the submit gates;
:mod:`langslice.job.settings` is the job's settings and its tool table, and
:mod:`langslice.job.plugins` loads the tool plugins a job names.

Layer: the job imports the core and the runtime only
(``tests/repo/test_import_layers.py``).
"""
