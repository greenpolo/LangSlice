"""SPOmiAlign as a script calls it (``langslice.engines.spomialign``): the fit and its parts.

Licence and credit: the method is SPOmiAlign's (Wang et al. 2026, Brief Bioinform;
wangyiyuyang/SPOmiAlign at commit c7f8b7a), written here from what its
``align_and_process_images`` does. Its repository has no licence file, so none of its code is
copied. Its matcher, RoMa (Edstedt et al. 2024, CVPR), is the ``romatch`` package (MIT) at the
release SPOmiAlign vendors (0.1.2, its model code unchanged), a dependency of LangSlice;
DINOv2's weights are Apache-2.0.
"""
