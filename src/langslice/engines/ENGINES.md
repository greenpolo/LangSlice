# LangSlice's engines: what each is, what its paper showed, what LangSlice's tests found

Read this before you choose a fit for a section. Each engine's call and arguments are in
`LIBRARY.md` and `help(name)`; this file says what the engine is built to do and where it fails.
Paper numbers come from each method's own publication, scored the authors' way, and do not
compare across papers.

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

Time per section (three jobs sharing one GPU): FireANTs, SPOmiAlign and the Elastix affine
take one to a few seconds, the Elastix B-spline 5 to 17 s, emlddmm and STalign tens of seconds.

Limits: one brain per dataset, situations tagged by eye, a start that borrowed the curator's
turn and scale. An agent's own placement may be closer than this start. A closer start
helps the local fits (Elastix, FireANTs, STalign) more than SPOmiAlign.

## SPOmiAlign (`langslice.engines.spomialign`)

- **Method.** It renders the section and the atlas plane as images and matches them with RoMa:
  dense feature matching on a frozen DINOv2 backbone, trained on photographs of rigid scenes.
  It fits an affine to the 5000 most confident matches. The warp is the matches' displacements,
  filled in between them and smoothed.
  - It matches across the whole section, so it can recover from a poor start and place pieces
    that moved.
  - It has no outlier rejection, and no smoothness beyond the blur.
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
  - About 50 s a section.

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
- LangSlice's test did not run it.
