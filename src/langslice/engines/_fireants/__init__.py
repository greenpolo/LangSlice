"""FireANTs SyN: the engine call, the fit jobs, the ``fireants_syn`` tool and the script call.

:mod:`.engine` runs FireANTs on plain arrays (on the GPU's queue when there is
one); :mod:`.fit` runs prepared fits, several at once; :mod:`.jobs` resolves a
tool call into fit jobs and their cache keys; :mod:`.tool` is the
``fireants_syn`` tool, :mod:`.rows` its reply rows; :mod:`.api` is
``langslice.engines.fireants``.
"""
