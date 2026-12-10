"""FireANTs SyN as a script calls it: the engine call, the fit jobs and the script call.

:mod:`.engine` runs FireANTs on plain arrays (on the GPU's queue when there is
one); :mod:`.fit` runs prepared fits, several at once; :mod:`.jobs` resolves a
call into fit jobs and their cache keys; :mod:`.options` holds the choices and
the engine check; :mod:`.api` is ``langslice.engines.fireants``.
"""
