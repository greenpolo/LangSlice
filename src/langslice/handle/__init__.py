"""The script door: ``langslice.open_job``, ``create_job`` and the job handle.

:mod:`.job` opens a job folder as a :class:`~langslice.handle.job.JobHandle`,
whose methods are the run's tools and whose ``atlas``, ``section(...)`` and
``write(...)`` are the library's (:mod:`langslice.library`); :mod:`.replies`
shapes a tool's reply for a script, :mod:`.reference` is ``help(job)``'s
index and :mod:`.script_context` the context a script's own writes are
recorded under.
"""
