# STalign in LangSlice

STalign 2.0's method (Clifton et al. 2023, Nat Commun), on LangSlice's own LDDMM, as a
script calls it: `langslice.engines.stalign(sections, ...)` returns deformation registrations and
`langslice.engines.stalign_plane(sections, ...)` position registrations at each section's searched
plane and `langslice.engines.stalign_3d(sections, ...)` deformation registrations held at the plane
its 3-D fit finds, nothing written; `job.write` writes the ones the script keeps.

- `api.py`: the calls; `plane.py`: the plane search over the sections; `slice3d.py`: the
  3-D-to-slice fit, read onto a plane.
- `settings.py` (the fits and mixture weightings taken), `mixture.py` (STalign's EM mixture weighting as an LDDMM mixture).
  Every fit is LangSlice's `LDDMMRegistration` (`engines/lddmm`: STalign's energy, its sigmaR
  and steps, its affine and landmark terms and its 3-D-to-slice fit, on
  `stackfit.VelocityField`), in LangSlice's process;
  the tests compare it with STalign's own outputs recorded in `tests/data/vendored`.

## STalign's method, LangSlice's code

LangSlice uses STalign's method (LDDMM with its EM mixture weighting of the section's pixels, its
data-driven regularizer and steps, its affine, landmark and 3-D-to-slice terms; Clifton et al.
2023, Nat Commun 14:8123), not its code: every fit is LangSlice's own `LDDMMRegistration`. The
tests hold it to STalign 2.0's outputs (JEFworks-Lab main 8a84bf1f) recorded on small inputs in
`tests/data/vendored`.

## The plane search

`stalign_plane(sections, section_image="preprocessed", atlas_image="nissl")`: STalign's plane
search on LangSlice's stages, per section from its written placement: the section is registered
in plane (Elastix's affine, 2 levels of 150 steps) at each of STalign's 27 candidate planes about
its own (`planes_near`: tilts of -6, 0 and 6 degrees in pitch and yaw, shifts of -300, 0 and 300
um along the slicing axis), each fit is scored by the share of the section image's variance the
atlas image explains under it (`matched_fraction`, a gain and an offset per channel), and the
best plane is searched again on grids three and nine times finer about the winner of the
round before. Each registration holds the
in-plane transform at the plane found (`at_position_mm`, `at_angles`, the section's own pair);
a section whose candidates all fail is in `.failed`. The same search with another method or
score is `register(sections, method, at=planes_near).best_per_section(score)`.

## The 3-D-to-slice fit

`stalign_3d(sections, section_image="preprocessed", atlas_image="nissl", kernel_um=500.0,
displacement_um=94.0, iterations=2000)`: STalign's `LDDMM_3D_to_slice` on `LDDMMRegistration`,
per section, from its written placement (STalign's plane pre-fit is `stalign_plane`, a call of
its own): `iterations` steps of the 3-D affine (STalign's fixed steps and its step control) and
the 3-D warp of the atlas image read at 50 um (`a` `kernel_um`, `sigma_disp` `displacement_um`,
STalign's 3-D sigmaR, its classic mixture weighting with spreads 2 and brightnesses 3 and 0). The fit
carries each section pixel to an atlas point (`build_transform3D`); those points lie on a curved
surface. A LangSlice deformation lies on one plane, so the registration keeps the plane at the
stack's cutting angles through the tissue's centre (its position, held there with `at_angles`)
and each pixel's point projected onto it as the deformation; `meta` holds how far the points lie
off that plane (`off_plane_um`: median and max) and the angles of the surface's own best plane
(`own_angles`, none past the tilt limit). The 3-D fit has no landmark term. Sections run one
after another, on the GPU when there is one; a section whose surface leaves the atlas is in
`.failed`.

## The call

`stalign(sections, section_image="preprocessed", extra_images=(), atlas_image="nissl",
kernel_um=500.0, displacement_um=94.0, mixture="classic", artifact=False, match_sd=None,
background_sd=None, artifact_sd=None, background_mean=None, artifact_mean=None,
iterations=2000, fit="warp", landmarks=False, landmark_sd_um=20.0)`: STalign's 2-D `LDDMM`
per section at its written placement, one section after another, as LangSlice's
`LDDMMRegistration` with STalign's EM mixture weighting as its mixture (`mixture.py`, rounds of
`stackfit.mixture_weights`), in this process. It runs on the GPU at float32 when there is one,
else on the CPU at float64 (device `auto`). `kernel_um` is STalign's `a`, the width of the kernel that smooths the velocity,
not a Gaussian sigma on the displacement. With `fit="both"` the affine is refitted with the
warp (`refit_affine`: `epL` and `epT` chosen from the images as STalign chooses them) and the whole map is the deformation given
over the section's linear placement; a section that holds a deformation is refused it
(`PRECONDITION`). With `landmarks=True` the section's landmark pairs on its current plane are
STalign's `pointsI` and `pointsJ` (`sigmaP` is `landmark_sd_um`; on a section that holds a
deformation each atlas end is the fixed image grid pixel that deformation carries nearest it); a
section without pairs is refused (`PRECONDITION`); the pairs pull through STalign's point term
(`fixed_points`, `moving_points`: each moving point flowed forward by the velocity's inverse).
`landmarks={section id: (section_xy, atlas_um[, sd_um])}` gives a script's own pairs in place of
the saved ones: image file pixels and atlas micrometres, with an optional `sigmaP` per pair
(`LDDMMRegistration`'s `landmark_sd_um` takes one per pair); STalign's `sigmaP` is one number.
`fit="warp"` holds the transform and bends only; on a section that holds a deformation (a
landmark warp, an earlier fit) the atlas is first carried through it, so the landmark move is
kept. Each registration carries STalign's own mixture weights; a section that cannot be fitted is in
the answer's `.failed`.

Inputs: the section image named by `section_image` (`section.image`), grey, scaled slide 0 / tissue 1 at 10 um,
with each `extra_images` image as one more channel, the atlas image (`atlas.reslice` at the section's plane) at 50 um with the published
two-channel recipe, marked damage (with the native margin) painted as atlas background. Mixture
defaults are STalign's own (`classic`, sigmaM 1, sigmaB 2, sigmaA 5); on the sections tried so
far they set nothing aside.

## Checked (2026-10-18)

- Rat sagittal s139 with a noisy landmark warp: the bend landed in 33 s (GPU), started from the
  landmark warp.

## Limits (the engine's own)

Takes no section mask (it sorts the section's pixels itself). The section image and any
`extra_images` are fitted jointly against one atlas image. Brightness: slide 0, tissue 1.
