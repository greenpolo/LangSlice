"""The job layer: one job folder per stack, next to its images.

``<images>/langslice/`` holds everything LangSlice writes for a stack
(:mod:`langslice.job.folder.layout`): ``job.json`` (settings and the folder's
format version), the state checkpoint, the section histories
(:mod:`langslice.job.steps.history`), the per-section folders, the pictures
the model was shown with their layers (:mod:`langslice.job.views`), the
exports (:mod:`langslice.job.exports`: QuickNII and VisuAlign, ABBA,
DMC-BrainMap and ``registration.json``) and logs. Saved jobs are found by id
through a small index (:mod:`langslice.job.folder.index`). The
:class:`~langslice.job.job.Job` (:mod:`langslice.job.job`) owns the state,
the journal, the checkpoint (:mod:`langslice.job.state_file`) and the submit gates;
:mod:`langslice.job.settings` is the job's settings and its tool table.

The operations on a job are here too: what every tool body shares
(:mod:`langslice.job.run`), the writes (:mod:`.changing`), the reads and
pictures (:mod:`.looking`), :mod:`.submit` and :mod:`.landmarks`; and what a
script works with: :mod:`.section`, :mod:`.atlas`, :mod:`.masks`,
:mod:`.picture` and :mod:`.pictures`, proposals (:mod:`.proposal`,
:mod:`.proposals`) written through :mod:`.writes`, :mod:`.exchange`,
:mod:`.history`, :mod:`.context` and the window's work lines
(:mod:`.activity`).

Layer: the job imports the core and the runtime only
(``tests/repo/test_import_layers.py``).
"""
