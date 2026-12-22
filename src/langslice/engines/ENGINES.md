# LangSlice's engines: what each is, what its paper showed, what LangSlice's tests found

Read this before you choose one of these engines for a section. Each engine's call and
arguments are in `LIBRARY.md` and `help(name)`; this file says what the engine is built to do
and where it fails.
Paper numbers come from each method's own publication, scored the authors' way, and do not
compare across papers.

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
| intact | Elastix B-spline and SPOmiAlign, about 20 µm ahead of FireANTs SyN and STalign, in four of five brains | B-spline vs FireANTs: −24, −24, −21, −64, +3 |
| in separate pieces (a detached cerebellum or bulb, cortex apart from the brainstem) | SPOmiAlign's warp, after either affine | −116, −72, −55 (not significant), −228 against Elastix → FireANTs; mostly its repair of an Elastix affine that slipped |
| one hemisphere, from a start over the whole brain | SPOmiAlign with the lost half marked: 0.31 mm | every other engine 1.8 to 2.0 mm, marks or not |
| one hemisphere, started on the half that is there | Elastix → FireANTs with the marks as moving mask: 0.22 mm | SPOmiAlign 0.31 mm; Elastix → FireANTs closer on 36 of 48 sections |
| missing most of the plane (cortex strips without the brainstem; 6 sections, 2 brains) | the start, not the engine | 1 to 10 mm from a whole-brain start under every engine (SPOmiAlign furthest); `section.initial_transform(regions=["Cx"])` alone brought 5 of 6 to 0.5 to 1.1 mm, and no fit after it improved them |

Folding:
- Elastix B-spline, STalign and emlddmm never folded in this test.
- FireANTs SyN folded at most 0.4% of a section.
- SPOmiAlign's warp folded on about half the sections in pieces: over 1% of the area on one in seven, up to 16%.
- On unmarked missing tissue SPOmiAlign folded 24 to 57% of the section.

Time and memory per engine, with and without a GPU, are in the next section.

Limits: one brain per dataset, situations tagged by eye, a start that borrowed the curator's
turn and scale. An agent's own placement may be closer than this start. A closer start
helps the local fits (Elastix, FireANTs, STalign) more than SPOmiAlign.

## What each engine needs from the computer

Before every `register` call, LangSlice says on standard error what the call will cost on this
computer: the time of a fit and of the call, and the RAM and GPU memory a fit adds, from a short
trial of the method on the first section or from earlier fits of the same method (its own settings
first).
It refuses a call estimated at more than an hour, or a fit that needs more RAM than is free,
before any fit runs; to run it anyway, call it inside
`with langslice.engines.allow_long_fits():`. `langslice.engines.estimate(sections, method, ...)`
takes `register`'s arguments and returns the estimate without fitting. The table below is one
machine's measurements.

Measured on 2026-12-17 on dev b1e27149, the Elastix affine and STalign's CPU rows again on dev
1100c4aa (Intel Core Ultra 9 285K, 24 cores, 127 GB RAM, RTX 5090 32 GB). The fits ran in the calling process on the rat sections of Kondo F23, one at a time, with
no other job on the machine. The library is still being optimized, so check `machine` and time a
section yourself when it matters.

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
| FireANTs affine | 0.4, 0.6 GB | 2.4 | 2.8 | 2.4 GB | none |
| FireANTs SyN | 2, 0.8 GB | 14 | 17 | 3 GB | none |
| SPOmiAlign affine | 0.7, 5.8 GB | 30 | 50 | 10 GB on the CPU, 3.3 GB with a GPU | 1.6 GB of weights on first use |
| SPOmiAlign warp | 2.3, 5.8 GB | 33 | 52 | 10 GB on the CPU, 3.6 GB with a GPU | the same weights |
| STalign warp | 7, 1.3 GB | 550 | 800 | 3 GB | none |
| emlddmm warp (10-section stack) | 1.7, 3.3 GB | 6 | 5 | 6.4 GB | none |
| DeepSlice | not measured since DeepSlice 1.3.0 (torch) | | | | 250 MB of weights on first use |

Reading it:
- **Without a GPU:**
  - Elastix, FireANTs, emlddmm and DeepSlice run at seconds a section.
  - SPOmiAlign at half a minute to a minute; it needs about 10 GB of RAM.
  - STalign at 9 to 13 minutes a section: on a computer without a GPU, leave it out unless one
    section needs it.
- **On a small GPU:** SPOmiAlign needs about 6 GB of GPU memory and emlddmm about 3 GB for a
  10-section stack, more for a longer one. FireANTs and STalign fit in 1 to 2 GB.
- **On a large GPU:** the engine service runs several fits at once (`machine` shows the GPU
  slots), so one call over many sections costs less than many calls.
- **Threads:** emlddmm was no slower on 4 threads than on 24; the Elastix affine, FireANTs and
  SPOmiAlign were 1.2 to 4.4 times slower on 4.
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
  LangSlice for linear placement, 146 µm (emlddmm 149, STalign 251).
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

## FireANTs (`FireantsAffineRegistration`, `FireantsSyNRegistration`, `FireantsGreedyRegistration`)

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
  - Its affine slipped where the start was far off.

## STalign (`langslice.engines.stalign`, `stalign_plane`, `stalign_3d`)

- **Method.** LDDMM, an affine plus a diffeomorphic warp, with a Gaussian-mixture term that
  treats unmatched pixels as background or artifact.
- **Paper** (Clifton et al. 2023, Nat Commun; spatial transcriptomics).
  - Landmark error 113 to 175 µm against 170 to 266 µm for a landmark affine on MERFISH
    sections.
  - The atlas plane was supplied, not searched.
  - The authors' named failures: local minima, sections that differ strongly (which need
    landmarks), and holes or missing tissue that the deformation alone cannot model.
- **In LangSlice's test.**
  - The STalign warp after Elastix was level with FireANTs.
  - STalign's own affine plus warp ("both") was the furthest of the warps.
  - It refused sections missing most of their plane.
  - About 7 s a section on a GPU and 9 to 13 minutes on a CPU (see the table above).

## emlddmm (`langslice.engines.emlddmm`, `emlddmm_plane`)

- **Method.** It fits the whole stack at once: one 3-D affine, each section's rigid motion and
  one 3-D warp. An EM step labels pixels as tissue, missing tissue or artifact, and it fits a
  local contrast per block.
- **Paper** (Tward et al. 2025, Nat Commun).
  - On 5 Nissl sections, 84% of brain-boundary pixels lay within one pixel at 50 µm, against
    26% for DeepSlice.
  - Its weakest structure was the lateral ventricle.
  - About 8 h a brain on 16 CPU threads, about 10 times faster on a GPU.
- **In LangSlice's test.**
  - As a warp after Elastix it was level with FireANTs on intact sections.
  - It never folded.
  - Its slot width must keep every section in a slot of its own; a wider one is refused with
    the widest that works.

## DeepSlice (`langslice.engines.deepslice`)

- **Method.** A network that predicts each section's atlas plane, position and in-plane affine
  from a 299-pixel image, voting the stack's angles.
- **Paper** (Carey et al. 2023, Nat Commun).
  - Mouse coronal sections against the Allen atlas: median error about 165 µm, against 195 µm
    for expert humans.
  - Weaker at the rostral and caudal ends, and on sparse or low-background sections.
  - No deformation.
- LangSlice runs it only on the Allen mouse atlas cut coronally; LangSlice's comparison test did not run it.
