"""The Elastix affine as a script calls it: the engine call, the fit and the script call.

:mod:`.engine` runs Elastix (itk-elastix) on plain arrays, in worker processes;
:mod:`.fit` makes one fit of a section from its prepared stain and atlas
images; :mod:`.script_fit` is one fit written nowhere; :mod:`.api` is ``langslice.engines.elastix``.
"""
