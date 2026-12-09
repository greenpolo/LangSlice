"""The Elastix affine: the engine call, the fit, the ``elastix_affine`` tool and the script call.

:mod:`.engine` runs Elastix (itk-elastix) on plain arrays, in worker processes;
:mod:`.fit` makes one fit of a section from its prepared stain and atlas
images; :mod:`.tool` is the ``elastix_affine`` tool and one fit written
nowhere; :mod:`.api` is ``langslice.engines.elastix``.
"""
