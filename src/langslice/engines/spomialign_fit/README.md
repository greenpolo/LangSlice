# SPOmiAlign in LangSlice

SPOmiAlign (Wang et al. 2026, Brief Bioinform) as a script calls it:
`langslice.engines.spomialign(sections, fit, rigid, mask, section_image, atlas_image,
smoothness_um, matches, max_match_shift_um, initial_transform, atlas_window, device)` returns transform or deformation registrations, nothing written;
`job.write` writes the ones the script keeps. `spomialign_matches(section, ...)` is the
matching alone (image file pixels, atlas micrometres, certainty), and `spomialign(...,
landmarks=)` fits matches from anywhere instead of RoMa's.

- `api.py`: the call, each section's run and its registration.
- `canvas.py`: a section and its atlas plane on one canvas.
- `matching.py`: RoMa's matches as SPOmiAlign takes them (the grid, the edge weighting, the
  suppression, the ranking).
- `engine.py`: one section's matching in the machine's GPU queue, and the fits on its matches.

It runs in LangSlice's process. SPOmiAlign's method (wangyiyuyang/SPOmiAlign, commit
c7f8b7a) is written here from what its `align_and_process_images` does; none of its code is
copied. Its matcher, RoMa, is its own package `romatch` (MIT), at the release SPOmiAlign
vendors (0.1.2, its model code unchanged), a dependency of LangSlice, as torch and OpenCV
are. RoMa and torch are imported only when a call runs.

## Where it runs

`device` (default `auto`): the first GPU when torch sees one, else the CPU, `cpu`, `cuda` or a numbered GPU. A
call works on four sections at once on a GPU (`SECTIONS_AT_ONCE`; one without), one of them on the device: loading the
matcher and matching a section hold a slot of the machine's GPU queue (`gpu_turn`,
which FireANTs, STalign and emlddmm take too), while the other sections' canvases, fits on
their matches and registrations are made on the CPU. The matcher stays loaded between sections and
calls. RoMa's weights
load from torch's hub cache (`TORCH_HOME`, else `~/.cache/torch`; on Windows
`%USERPROFILE%\.cache\torch`), `hub/checkpoints`.

## What a call does

`fit` (`"transform"`, `"warp"`) and `rigid` choose the engine's mode: `"transform"` is
SPOmiAlign's `affine`, or with `rigid` its `rigid`; `"warp"` its `bspline`. `rigid` with
`"warp"` is refused `BAD_ARGUMENT`: fit and write the transform, then fit the warp
on it.

1. **Refusals first**, per section, before the engine runs:
   `PRECONDITION` (no transform: SPOmiAlign starts from the placement), and
   `PRECONDITION` for rigid or affine on a section that holds a
   deformation (a new transform would clear it; a landmark warp is a deformation).
2. **Canvas.** Rigid and affine: the atlas plane at the section's position and
   cutting angles, upsampled to about 1536 px on its long edge, with the section image
   named by `section_image` (default `preprocessed`) resampled onto it through its current transform (this stands in for
   the published user's hand-picked plate and hand rotation). Warp on a section that holds a
   deformation, with `initial_transform="current"` (the default): the fixed image grid, with
   the atlas resampled onto it through that deformation (`section.native_xy()`), so the warp
   lands on top of a landmark warp, as STalign's does. With `"linear"` the warp's canvas is the
   atlas plane, as for a section without one, and the registration replaces the deformation.
3. **Atlas image.** The atlas image the call names (default `nissl`: LangSlice's borrowed
   Nissl `ccfv3augmented_nissl` where the job offers it, on an Allen CCFv3 atlas, else
   `template`, which on `ccfv3augmented_mouse` is already the averaged Nissl) is rendered
   as SPOmiAlign's published reference looks, a brightfield Nissl plate: white background,
   dense tissue dark, through the percentile window `atlas_window` (default 0.5 and 99.5 of
   the image inside the brain).
4. **Matching.** SPOmiAlign's own steps: both images resized to 1152 x 864, RoMa outdoor
   matches (coarse resolution 560, upsampled to the grid), edge weighting (constants as the
   authors fixed them), 3 x 3 grid NMS. RoMa's optional fused local-correlation CUDA kernel
   (`fused-local-corr`, Linux only) is off everywhere: RoMa computes the same local
   correlation in plain torch, a little slower and with more GPU memory. Damage is
   handled as the native fits handle it: the marked regions are painted as background in
   the atlas image, and matches whose atlas end falls in them or within the native margin
   (0.1 mm, scaled to the atlas's brain size) are dropped, and with `max_match_shift_um` the
   matches whose two ends lie further apart than that on the canvas (it is on the atlas's
   scale, so the distance is from where the fit starts); then the `matches` most confident
   of the rest are kept (the paper's K, "typically 5000"; the default). The refill after the
   drop is LangSlice's rule.
5. **Fit**, by transform:
   - `rigid`: `fit_rigid_transform`.
   - `affine`: least squares.
   - `warp`: SPOmiAlign's `bspline` mode, the displacement field alone on the current
     registration. Despite the name it is no B-spline: each pair's displacement, filled in
     between the pairs (TELEA inpainting, held to the range of the pairs' own values: past
     the outermost pairs TELEA carries gradients on beyond them) and blurred with a Gaussian of
     `smoothing_px` (default 15, `fit_bspline_transform`'s) on the 1152 x 864 grid.

   None rejects outlier pairs (the dropped homography mode was the only one with RANSAC);
   `max_match_shift_um` is LangSlice's limit on them.
   The linear part is made through `section.transform_from`, the full map through
   `section.deformation_from`; each registration carries the engine's own numbers (the matcher,
   the mode, the 1152 x 864 working grid and its micrometres per pixel,
   `smoothing_sigma_px`, the pairs, the canvas).

RoMa's weights (`roma_outdoor.pth`, 445 MB; `dinov2_vitl14_pretrain.pth`, 1.2 GB) download
into torch's hub cache on first use.

Licence and credit: the method is SPOmiAlign's (Wang et al. 2026, Brief Bioinform), whose
repository has no licence file, so no SPOmiAlign code is copied here; these modules are
written from what its code does. RoMa (Edstedt et al. 2024, CVPR) is MIT, DINOv2's weights
Apache-2.0.

## Checked

2026-10-17, Carey 04-0180:

- **Engine control.** An image paired with itself returns the identity within
  0.3 px. Known shifts of 25 and 30 px are recovered at the canvas centre to
  within a few px, with 1-3 % spurious scale: SPOmiAlign's unweighted affine.
- **Damage exclusion.** With `CTX:right` marked on s0220, the right cortex and
  hippocampus reach SPOmiAlign as background and 4 of the top 5000 matches still
  fell in the zone and were replaced. That cortex is intact on s0220, so the fit
  shifts: marking intact tissue costs the fit.
- **Atlas image differs from the alone arm.** On Carey, the method-alone arm reads
  the atlas's local `single_animal_nissl.tiff` (atlasapi v1 folder); the call's default
  there is the atlas's template, the averaged Nissl, a smoother picture. The two arms
  therefore match against different Nissl images.

2026-10-19:

- **Landmarks kept.** Rat sagittal s139 with a noisy landmark warp (the displaced
  cerebellum): `warp` started from the landmark warp and the cerebellum stayed in the atlas cerebellum, while the forebrain moved into its
  outlines (10 s on the GPU, model load included).
- **Carey s0314, rigid then warp (an older run with smoothing_px 30).** Ventricles and dorsal cortex closer;
  the 300 most confident pairs sit in dorsal cortex and striatum, almost none ventrally, so
  the ventral warp is filled in from far away and stretched the ventrolateral edge
  (flags FOLDS 0.5 %, visceral cortex expanded 2.4x).

2026-12-21, PV rat 25206 (horizontal, 53 sections), from Sonnet 5.6's run:

- **False matches.** Warped from an outline fit, s048, s049 and s050 came out with largest
  displacements of 14 to 18 mm (median about 0.5 mm): a few confident matches across the
  section. Warped again on top of that warp, they stayed there, since the second warp's
  canvas was drawn through the first. Started from the linear placement and with matches over
  1.5 mm dropped, the largest displacement of all 53 sections was 1.5 mm or less. The false
  matches were the cause: TELEA's overshoot past the pairs, about a tenth of their range on a
  plain ramp of pairs, is far too small to throw tissue millimetres.

## Limits (the engine's own)

One RGB image pair per call. No weighting in the matcher: a section mask can only drop matches whose section end has weight under 0.5 and it estimates no mask of its own. Brightness: 8-bit, Nissl rendered dark on white. `smoothness_um` (a Gaussian sigma on the displacement field, as FireANTs' is) becomes `smoothing_px` per section from the canvas geometry.

A call whose RoMa weights are missing from torch's hub cache and cannot be downloaded is
refused with `ENGINE_UNAVAILABLE`, naming their URLs. Any other failure to load the matcher or to run on the device is `FIT_FAILED`.
