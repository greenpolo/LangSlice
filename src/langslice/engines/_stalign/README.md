# STalign in LangSlice

STalign 2.0 (Clifton et al. 2023, Nat Commun; JEFworks-Lab main 8a84bf1f, GPL-3.0) as a
script calls it: `langslice.engines.stalign(sections, ...)` returns deformation proposals and
`langslice.engines.stalign_plane(sections, ...)` position proposals at each section's searched
plane and `langslice.engines.stalign_3d(sections, ...)` deformation proposals held at the plane
its 3-D fit finds, nothing written; `job.write` writes the ones the script keeps.

- `api.py`: the calls; `plane.py`: the plane search over the sections; `slice3d.py`: the
  3-D-to-slice fit, read onto a plane.
- `settings.py` (constants, `Options`), `prepare.py` (a section's target image and the atlas
  source), `landing.py` (each section's fit and its proposal).
- `engine.py`: the STalign calls, in LangSlice's process; STalign is imported when a call runs.

## STalign itself

STalign is vendored: `src/langslice/_vendor/stalign/` holds the Python files of its `STalign/`
package at JEFworks-Lab/STalign commit 8a84bf1facc5173f7155400867a09c302125904e, unchanged,
with its GPL-3.0 `LICENSE` and a header in `__init__.py` naming the commit. Its optional C++
engine (`STalign/_cpp`, the compiled `_stalign_cpp`) is not included, so STalign runs its
pure-torch engine on the CPU as on the GPU (`backend_info()` reports `torch`). It needs nothing
beyond LangSlice's own dependencies (numpy, torch, matplotlib); `pandas`, `requests` and `pynrrd`
are imported only by STalign's atlas download and analysis helpers, which LangSlice does not call.

## The plane search

`stalign_plane(sections, section_image="preprocessed", atlas_image="nissl")`: STalign's own 3-D
`LDDMM_3D_to_slice` with `niter=0` and `prefit=True` per section, from its written placement: its
pre-fit tries a grid of starts (tilts of -6, 0 and 6 degrees about either in-plane axis, shifts
of -300, 0 and 300 um along the slicing axis) and refines the best, with no warp, against the
atlas image read at 50 um. It runs on the CPU in STalign's worker processes, sections side by
side. Each proposal moves the section to the position found and holds at the plane found
(`at_position_mm`, `at_angles`, the section's own pair); a section whose search fails, or whose
plane is past the atlas's tilt limit, is in `.failed`. The cutting angles are written for the
whole stack with `job.write(..., angles=)`.

## The 3-D-to-slice fit

`stalign_3d(sections, section_image="preprocessed", atlas_image="nissl", kernel_um=500.0,
displacement_um=94.0, iterations=2000)`: STalign's `LDDMM_3D_to_slice` whole, per section, from
its written placement: the pre-fit above, then `iterations` steps of the 3-D affine and the 3-D
warp (`a` `kernel_um`, `sigma_disp` `displacement_um`, the sorting as in the call below). The fit
carries each section pixel to an atlas point (`build_transform3D`); those points lie on a curved
surface. A LangSlice deformation lies on one plane, so the proposal keeps the plane at the
stack's cutting angles through the tissue's centre (its position, held there with `at_angles`)
and each pixel's point projected onto it as the deformation; `meta` holds how far the points lie
off that plane (`off_plane_um`: median and max) and the angles of the surface's own best plane
(`own_angles`, none past the tilt limit). `LDDMM_3D_to_slice` has no landmark term. Sections run
one after another; a section whose surface leaves the atlas is in `.failed`.

## The call

`stalign(sections, section_image="preprocessed", extra_images=(), atlas_image="nissl",
kernel_um=500.0, displacement_um=94.0, sorting="classic", artifact=False, match_sd=None,
background_sd=None, artifact_sd=None, background_mean=None, artifact_mean=None,
iterations=2000, fit="warp", landmarks=False, landmark_sd_um=20.0)`: STalign's 2-D `LDDMM`
per section at its written placement, one section after another. With `fit="warp"` and no
landmarks it is LangSlice's `LDDMMRegistration` (`engines/_lddmm`: STalign's energy, its
sigmaR and step, on `stackfit.VelocityField`) with STalign's sorting as its mixture
(`sorting.py`, rounds of `stackfit.mixture_weights`), in this process; `fit="both"` and
landmarks run the vendored STalign in its worker. It runs on the GPU at float32
when there is one, else on the CPU at float64 (`Options`: `device` `auto`, `threads` 4, STalign's
`num_threads`). `kernel_um` is STalign's `a`, the width of the kernel that smooths the velocity,
not a Gaussian sigma on the displacement. With `fit="both"` the affine is refitted with the
warp (`epL` and `epT` at STalign's own steps) and the whole map is the deformation proposed
over the section's linear placement; a section that holds a deformation is refused it
(`PRECONDITION`). With `landmarks=True` the section's landmark pairs on its current plane are
STalign's `pointsI` and `pointsJ` (`sigmaP` is `landmark_sd_um`; on a section that holds a
deformation each atlas end is the fit-grid pixel that deformation carries nearest it); a
section without pairs is refused (`PRECONDITION`). `fit="warp"` holds the transform and bends only; on a
section that holds a deformation (a landmark warp, an earlier fit) the atlas is first carried
through it, so the landmark move is kept (the 2026-10-18 test: kept on all six
displaced-tissue sections, while STalign's own landmark term failed on one). The fit draws no
figures (`draw=False`) and reads its energy per iteration from the `Esave` entry of STalign's
result, which the vendored `_result` adds (`fit="both"` and landmarks). Each proposal carries STalign's own sorting
weights; a section that cannot be fitted is in the answer's `.failed`.

Inputs: the section image named by `section_image` (`section.image`), grey, scaled slide 0 / tissue 1 at 10 um,
with each `extra_images` image as one more channel, the atlas image (`atlas.reslice` at the section's plane) at 50 um with the published
two-channel recipe, marked damage (with the native margin) painted as atlas background. Sorting
defaults are STalign's own (`classic`, sigmaM 1, sigmaB 2, sigmaA 5); on the sections tried so
far they set nothing aside.

## Checked (2026-10-18)

- Rat sagittal s139 with a noisy landmark warp: the bend landed in 33 s (GPU), started from the
  landmark warp.

## Limits (the engine's own)

Takes no section mask (it sorts the section's pixels itself). The section image and any
`extra_images` are fitted jointly against one atlas image. Brightness: slide 0, tissue 1.
