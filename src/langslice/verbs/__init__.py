"""The verbs: every agent tool over a run, the steps every call goes through and the script door.

One module per tool holds its body (``<tool>_tool``, over a
:class:`~langslice.job.run.Run`; the operation it calls is the job's);
:mod:`.catalog` binds the tool table to them, :mod:`.build` builds a run's
tools over its job and :mod:`.jobs` opens the job a door works on;
:mod:`.pipeline` is the steps every call goes through, :mod:`.descriptions`
the model-facing text, :mod:`.reference_card` the job folder's card,
:mod:`.lean` and :mod:`.view_options` shape replies, :mod:`.call_log` keeps
the calls a command or a script made.
"""
