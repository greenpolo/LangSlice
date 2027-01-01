# LangSlice's engines: what each is, what its paper showed, what LangSlice's tests found

Read this before you choose one of these engines for a section. It gives each call's arguments,
then what each engine is built to do and where it fails; a method's own settings are in
`help(name)`.
Paper numbers come from each method's own publication, scored the authors' way, and do not
compare across papers.

## The calls

Each call fits every section given (a `Section` or a list of them) and returns registrations not
written; every argument but `register`'s *terms* holds for every section, and a setting of one
section's own is a call of its own. A failed section is in `.failed` with its refusal, which says
why.

`langslice.engines.register(sections, method, ...)`:
- *method*: any object with `register(fixed, moving, ...)`, a solver of your own included; its
  `parallel_fits`, where it has one, is how many fits run together on threads.
- *fixed*: a section image's name, a list of names (stacked as channels), an `Image` in the
  section's millimetres or a fixed image grid array (channels last for several).
- *moving*: an atlas image's name, `annotation`, a volume on the atlas grid (each through
  `job.atlas.reslice(plane, image=...)`), an array on the plane's native pixels (that reslice's
  shape, channels last for several) or an `Image` in atlas micrometres. Anything else a fit
  should compare (an edge channel, intensities brought to 0..1, a coarser grid) is an image or
  array you make and give here.
- *initial_transform*: None (the section's placement), a `Transform` (`langslice.AffineTransform`),
  a registration holding a transform (`section.transform_from(matrix)`), a displacement field
  registration at the section's own plane, written or not (`section.pieces_deformation`
  gives one), or `"current"` (placement and deformation).
- *fixed_mask*: a fixed image grid array (bool, or weights in 0..1, which FireANTs weighs by
  and Elastix keeps at 0.5 or more) or an `Image`;
  *moving_mask*: a bool array on the section's native plane (`section.plane.mask(regions)`) or
  an `Image`. No mask by default.
- *damage*: the section's marked damage (`mark_damage`), widened by
  `langslice.job.masks.damage_margin_um(section)`, is left out of the moving side: the method's
  moving mask is *moving_mask* (every pixel without one) times 0 there. False compares the marked
  regions too.
- *metric*, *weights*: as the method takes them, one entry per channel for a sequence.
- *terms*: `langslice.FitTerms(...)`, the same in every method, for every section; or a list
  of them (None for no term), one per section in order, so sections with tissue masks of their
  own fit together in one call, as fast as one call without terms. None is on by default, and
  LangSlice makes no mask for them:
  - *tissue_mask*: the tissue, a bool array on the fixed image grid that you made. Both terms
    below need it.
  - *edge_pull*: the weight of an outline channel added to both images: the tissue mask against
    the atlas's brain (annotation above 0, or *atlas_mask*, a bool array on the native plane),
    each blurred by *edge_sigma_um* (100 µm) and compared by mean squares. 3 beside the image
    metric's 1 pulls the tissue's edge onto the atlas outline.
  - *ignore_atlas_beyond_um*: everything further than this from the tissue at the start is
    left out on both sides: empty slide, and the atlas of lost tissue, which otherwise pulls the
    tissue's edge out over the hole. Both sides matter in FireANTs, because SyN warps a fixed
    mask with the tissue. Lost atlas nearer the tissue than this still counts.
  - *landmarks*: rows `[x, y, atlas_x, atlas_y]`, or with a weight after them: a fixed image
    grid pixel and the native atlas pixel it belongs at, pulled together inside the fit. Each
    method adds weight times distance (mm), summed and divided by N, to its metric. Elastix
    uses its `CorrespondingPointsEuclideanDistanceMetric` and repeats a point to weight it;
    FireANTs pulls the tissue within `landmark_radius_um` (500 µm) of each landmark over as one.
    A method of your own gets them as `landmarks=` (a `langslice.Landmarks` of physical points)
    only when some are given.
  - *lost_atlas_falloff_um*: on the moving side, the atlas's brain where the section has no
    tissue at the start is weighed by a Gaussian of its distance to the tissue (this sigma), so
    lost tissue's atlas counts less the further it lies from the tissue, and the atlas
    outline *edge_pull* pulls to draws in with it. FireANTs weighs every pixel by its mask's
    value; Elastix's masks are binary, so it keeps the atlas within 1.18 sigmas of the tissue.
  - Inside *ignore_atlas_beyond_um* and without a falloff, *edge_pull* still pulls the tissue's
    edge toward lost atlas next to it, and how far the tissue follows is the method's
    stiffness: SyN's smoothed updates carry it further than the B-spline's bending penalty.
  - `FireantsSyNRegistration(loss=...)` adds a loss of your own, `loss(moved, fixed, mask)` on
    the images' channels warped to SyN's midpoint, to the fit's.

A section fails when its inputs cannot be made, the method fails, or its result cannot be
stored. An exception the method raises that is not a fit's failure (a bug in a method of your
own) is raised as it is.

`langslice.engines.spomialign(sections, ...)` starts from each section's written placement and
loads the model once:
- *fit*: `affine` or `rigid` (the section's transform) or `warp` (a deformation, on what
  *initial_transform* names).
- *section_image*, *atlas_image*: names, or images of your own as `register` takes them (a fixed
  image grid array or an `Image` in the section's millimetres, 0..255 as `section.image` gives,
  one grey channel: a cell-density image fits as a stain does; an atlas-grid volume or an
  `Image` in atlas micrometres).
- *mask*: a fixed image grid array (bool, or weights in 0..1); matches outside it are dropped.
  The section's marked damage is always left out.
- *matches*: how many of the most confident matches are fitted.
- *max_match_shift_um*: matches that move tissue further than this from where the fit starts are
  dropped (None keeps all). SPOmiAlign rejects no outliers of its own, and one confident false
  match across the section throws the warp there by millimetres; give the largest error the
  start can have.
- *initial_transform*: the warp starts on `"current"` (the section's registration, its
  deformation included; the warp is added to it) or `"linear"` (its linear placement alone; the
  warp replaces the deformation it holds, the way to fit a bad warp again). A transform written
  again unchanged keeps the deformation.
- *smoothness_um*: the warp's Gaussian sigma.
- *atlas_window*: the percentiles of the atlas image inside the brain that map to black and to
  white.
- *device*: `auto` (the first GPU torch sees, else the CPU), `cpu`, `cuda` or a numbered GPU.

`langslice.engines.deepslice(sections, ...)` runs DeepSlice once over the sections. Each
registration holds at DeepSlice's plane (`position_mm`, the stack's voted `angles`) and is the
section's in-plane transform read there; `section.placed_at(position)` keeps the position alone.
A section DeepSlice placed nowhere is in `.failed`.
- *order*: every section anterior to posterior, when the cutting order is known.
- *bad_sections*: left out of DeepSlice's vote (None: those with marked damage).
- *ensemble*: average DeepSlice's two mouse networks (the paper's model and its default).
- *long_edge*: the long edge in pixels of the image written for DeepSlice, which shrinks it to
  299 itself.

## Warps the agents wrote themselves

Test (2026-12-21): 21 agent registrations of the benchmark brains since 2026-12-16, each scored
against the curator's warp before and after its own warp. Where the agent wrote the warp in its
own code it lowered the median distance by 45 µm (closer on 7 of 10 registrations); where it
used these engines, by 43 µm (7 of 11). Neither route was ahead.

## What LangSlice's own test found

Test (2026-12-16): five benchmark brains, one per dataset and one curator each:
- two rat coronal brains (Kondo F23 and F25, brightfield BDA);
- one rat horizontal (PV 25206, DAB);
- one mouse horizontal (PV 81266, DAB);
- one mouse coronal of single hemispheres (Zhuang mouse 2, DAPI).

Every engine ran at its defaults from the same start: the curator's position and angles, the
right turn and scale, but 0.3 to 1.8 mm off in place. The score is the median distance between
the engine's atlas coordinates and the curator's warp. Differences under about 50 µm are within
what one curator can settle.

| section | what came closest | numbers (median µm, per brain) |
|---|---|---|
| intact | Elastix B-spline and SPOmiAlign, about 20 µm ahead of FireANTs SyN, in four of five brains | B-spline vs FireANTs: −24, −24, −21, −64, +3 |
| in separate pieces (a detached cerebellum or bulb, cortex apart from the brainstem) | SPOmiAlign's warp, after either affine | −116, −72, −55 (not significant), −228 against Elastix → FireANTs; mostly its repair of an Elastix affine that slipped |
| one hemisphere, from a start over the whole brain | SPOmiAlign with the lost half marked: 0.31 mm | every other engine 1.8 to 2.0 mm, marks or not |
| one hemisphere, started on the half that is there | Elastix → FireANTs with the marks as moving mask: 0.22 mm | SPOmiAlign 0.31 mm; Elastix → FireANTs closer on 36 of 48 sections |
| missing most of the plane (cortex strips without the brainstem; 6 sections, 2 brains) | the start, not the engine | 1 to 10 mm from a whole-brain start under every engine (SPOmiAlign furthest); a start matching the tissue's centre and size to the Cx regions' alone brought 5 of 6 to 0.5 to 1.1 mm, and no fit after it improved them |

Folding:
- Elastix B-spline never folded in this test.
- FireANTs SyN folded at most 0.4% of a section.
- SPOmiAlign's warp folded on about half the sections in pieces: over 1% of the area on one in seven, up to 16%.
- On unmarked missing tissue SPOmiAlign folded 24 to 57% of the section.

Time and memory per engine, with and without a GPU, are in the next section.

Limits: one brain per dataset, situations tagged by eye, a start that borrowed the curator's
turn and scale. An agent's own placement may be closer than this start. A closer start
helps the local fits (Elastix, FireANTs) more than SPOmiAlign.

## What each engine needs from the computer

Before every `register` call, LangSlice says on standard error what the call will cost on this
computer: the time of a fit and of the call, and the RAM and GPU memory a fit adds, from a short
trial of the method on the first section, kept for later calls of the same settings at a similar
image size and length whose fits run on the same kind of device (a GPU or the CPU). A method with no iterations to cut is not estimated. It warns of a call
estimated at more than an hour, or a fit that needs more RAM than is free, on the same line, and
runs it; `LANGSLICE_ESTIMATES=off` stops the estimate. The table below is one machine's
measurements.

Measured on 2026-12-17 on dev b1e27149, the Elastix affine's CPU row again on dev
1100c4aa (Intel Core Ultra 9 285K, 24 cores, 127 GB RAM, RTX 5090 32 GB). The fits ran in the calling process on the rat sections of Kondo F23, one at a time, with
no other job on the machine. The library is still being optimized, so time a section yourself
when it matters.

How the columns were measured:
- Seconds per section are steady-state, after the first call has loaded its model and code.
- A first call costs about 5 to 15 s more.
- "4 threads" is the same machine limited to four CPU threads. It stands in for a laptop, but a
  2015 laptop's cores are slower still.
- RAM is the process's peak, about 1 GB of it LangSlice itself.

| engine | GPU: s per section, GPU memory | CPU, 24 cores: s per section | CPU, 4 threads: s per section | peak RAM | download |
|---|---|---|---|---|---|
| Elastix affine | CPU only | 1.2 | 5.3 | 1 GB | none |
| Elastix B-spline | CPU only | 5 | 6 | 2 GB | none |
| FireANTs SyN | 2, 0.8 GB | 14 | 17 | 3 GB | none |
| SPOmiAlign affine | 0.7, 5.8 GB | 30 | 50 | 10 GB on the CPU, 3.3 GB with a GPU | 1.6 GB of weights on first use |
| SPOmiAlign warp | 2.3, 5.8 GB | 33 | 52 | 10 GB on the CPU, 3.6 GB with a GPU | the same weights |
| DeepSlice | not measured since DeepSlice 1.3.0 (torch) | | | | 250 MB of weights on first use |

Reading it:
- **Without a GPU:**
  - Elastix, FireANTs and DeepSlice run at seconds a section.
  - SPOmiAlign at half a minute to a minute; it needs about 10 GB of RAM.
- **On a small GPU:** SPOmiAlign needs about 6 GB of GPU memory. FireANTs fits in 1 GB.
- **On a large GPU:** the engine service runs several fits at once (the launch prompt says
  how many), so one call over many sections costs less than many calls.
- **Threads:** the Elastix affine, FireANTs and SPOmiAlign were 1.2 to 4.4 times slower on 4
  threads than on 24.
- **DeepSlice** runs only on the Allen mouse atlas cut coronally; LangSlice refuses it on any
  other job.

## SPOmiAlign (`langslice.engines.spomialign`)

- **Method.** It renders the section and the atlas plane as images and matches them with RoMa:
  dense feature matching on a frozen DINOv2 backbone, trained on photographs of rigid scenes.
  It fits an affine to the 5000 most confident matches. The warp is the matches' displacements,
  filled in between them and smoothed.
  - It matches across the whole section, so it can recover from a poor start and place pieces
    that moved.
  - It has no outlier rejection, and no smoothness beyond the blur. `max_match_shift_um=1500`
    drops matches that move tissue further than 1.5 mm from the start; `initial_transform="linear"`
    fits a warp again from the linear placement instead of on top of the one held.
- **Paper** (Wang et al. 2026, Brief Bioinform; spatial omics). It aligns to atlas planes the
  authors picked by hand.
  - Dice above 0.91 is reported for the ten best regions of one section only.
  - About 10 s per alignment.
  - The authors name its failures: weak or repetitive morphology, fragmented tissue, severe
    distortion, little shared tissue.
- **LangSlice thesis draft** (17 DAPI mouse brains): the closest published method after
  LangSlice for linear placement, 146 µm (emlddmm 149, STalign 251, neither in LangSlice).
- **In LangSlice's test:**
  - Best on sections in pieces, and on hemispheres from a far start with the lost half marked.
  - Worst on sections missing most of their plane unless they start from the regions present.
  - Worse than Elastix on five low-structure frontal DAPI sections.
  - PV rat 25206 (Dec 21 run): false matches threw parts of three sections 14 to 18 mm;
    started from the linear placement with matches over 1.5 mm dropped, all 53 stayed within
    1.5 mm.
- **Inputs.**
  - It draws the atlas as a Nissl plate, tissue dark on light, and matches the section image as
    it is.
  - It leaves marked regions out.
  - Look at every section it fits: its outline can balloon past the tissue or fold.

## Elastix (`ElastixAffineRegistration`, `ElastixBSplineRegistration`)

- **Method.** Intensity-based registration (mutual information by default). It is a local
  optimizer refining the transform it starts from, never a search. The B-spline is a free-form
  deformation on a control-point grid; it is not diffeomorphic by construction.
- **Paper** (Klein et al. 2010, IEEE TMI).
  - Three MR/PET/CT studies, no histology.
  - Its advice: fit the affine before the B-spline, use a coarse grid first, and use masks to
    leave artefactual edges out. The best settings differ per application.
- **In LangSlice's test.**
  - The affine slipped where the start was far off or the tissue lay in pieces.
  - From a start on the right half it was the best base for FireANTs.
  - The B-spline after it was as close as SPOmiAlign on intact sections and never folded.
  - It runs on the CPU and keeps working while the GPU is busy.

## FireANTs (`FireantsSyNRegistration`)

- **Method.** Diffeomorphic registration on the GPU: SyN, from ANTs (Avants et al. 2008),
  optimized with Adam-like adaptive steps across scales. It is local, like Elastix.
- **Paper** (Jena et al. 2026, Nat Commun).
  - Better label overlap than ANTs on four of five brain-MRI sets.
  - About 1 s per brain-MRI call on a GPU.
  - Its benchmarks are 3-D MRI, CT and expansion microscopy, with its smoothing tuned per
    dataset by grid search. It has no validation on 2-D histology against an atlas, nor on
    torn or damaged tissue.
- **In LangSlice's test.**
  - At its defaults its SyN was about 20 µm further than the B-spline and SPOmiAlign on intact
    sections.
  - It folded little.
  - With a moving mask from the damage marks and a start on the tissue that is there, it was the
    best on single hemispheres.

## DeepSlice (`langslice.engines.deepslice`)

- **Method.** A network that predicts each section's atlas plane, position and in-plane affine
  from a 299-pixel image, voting the stack's angles.
- **Paper** (Carey et al. 2023, Nat Commun).
  - Mouse coronal sections against the Allen atlas: median error about 165 µm, against 195 µm
    for expert humans.
  - Weaker at the rostral and caudal ends, and on sparse or low-background sections.
  - No deformation.
- LangSlice runs it only on the Allen mouse atlas cut coronally; LangSlice's comparison test did not run it.
