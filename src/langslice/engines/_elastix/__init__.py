"""The Elastix affine as a script calls it: the engine call, the fit and the script call.

:mod:`.engine` runs Elastix (itk-elastix) on plain arrays, in worker processes;
:mod:`.fit` holds Elastix's fit settings (the fit on the grid is
:mod:`langslice.engines._shared.affine`); :mod:`.script_fit` is one fit written
nowhere; :mod:`.api` is ``langslice.engines.elastix``.
"""
