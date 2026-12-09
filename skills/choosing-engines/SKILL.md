---
name: choosing-engines
description: What each of LangSlice's fitting engines is (elastix_affine, fireants_syn, stalign_lddmm, spomialign, emlddmm_stack), what it takes and what it is built to handle, how to compare two fits, and how to fit sections that are partial or in pieces. Read it before the warp stage, or when a fit looks wrong.
---

# Choosing engines

You look at a section's overlay after its in-plane fit and the inner borders
are close but not on their tissue: the dentate gyrus a little off its cells,
a ventricle wall drawn across tissue. That is what a warp is for, and which
engine depends on the section. No engine has been shown to be best on every
kind of section, and every one of them gets some sections wrong, so every
fit is judged by its picture.

## The engines

| Tool | What it fits | How it matches the section to the atlas | Missing tissue |
|---|---|---|---|
| `elastix_affine` | the in-plane transform only | brightness, pixel by pixel ([elastix](https://elastix.dev)) | no term of its own: leave the lost regions out with `mark_damage` |
| `fireants_syn` | a warp | brightness, pixel by pixel; SyN, the deformable method of ANTs, on the graphics card (FireANTs, Jena et al. 2026, Nature Communications) | no term of its own: `mark_damage` |
| `stalign_lddmm` | a warp, or with `fit="both"` the transform and a warp | brightness, pixel by pixel; LDDMM (STalign, Clifton et al. 2023, Nature Communications) | an EM sorting of every pixel into tissue, background and artifact (`sorting`, `"em"` for sections with missing tissue) |
| `spomialign` | the transform, rigid or affine, a warp, or both in one call | matched points: a dense matcher trained on natural images (RoMa, on DINOv2 features) pairs distinctive points, and the fit follows the pairs (SPOmiAlign, Wang et al. 2026, Briefings in Bioinformatics) | tissue with no counterpart gives no confident pairs and does not pull the fit |
| `emlddmm_stack` | one smooth 3-D warp of the whole stack, and each section's transform | brightness; all sections at once (emlddmm, Tward et al. 2025, Nature Communications) | an EM sorting into tissue, background and artifact, so holes and debris are left out |

All of them leave out `mark_damage` regions; all but `stalign_lddmm` also
take a `mask` made with `make_mask` (`damage-and-masks`). `stalign_lddmm` and
`emlddmm_stack` also take `extra_images`: further section images, one channel
each, fitted together with `section_image`.

What the designs mean in practice:

- **Brightness engines** (elastix, FireANTs, STalign, emlddmm) compare
  intensities, so a section image whose contrast runs like the atlas image's
  helps them (`registration-playbook`).
- **SPOmiAlign** compares structure, not brightness, so it can align sections
  whose stain looks nothing like the atlas. It takes under a minute, and with
  `fit="both"` it fits the transform and the warp in one call. It draws the
  atlas as a brightfield Nissl, dark on white, and its matcher still sees
  polarity: on one DAPI brain an inverted section image (dark tissue on light)
  came closer to the human registration than the image as delivered, while on
  ISH, DAB and Nissl, already dark on light, inverting made it worse.
- **Sections with lost or mangled tissue:** the engines with a missing-data
  term (STalign with `"em"`, emlddmm, SPOmiAlign's matching) can carry on
  where marking every lost region is impractical; elastix and FireANTs rely on
  the marks.

## Fitting from cell maps

When the job has cell maps (the job statement lists their channels and what
each marks), `make_image` makes an image of them (`cells` `{channel: weight}`,
`cell_kernel_um`, default 60, STalign's own kernel). A fit reads it by name: as
`section_image` of `stalign_lddmm`, `emlddmm_stack` or `spomialign`, or as one
of `extra_images` of `stalign_lddmm` or `emlddmm_stack` beside a stain, whose
contrast map matches every channel to the atlas image at once. One `make_image`
call per channel keeps channels apart, each its own `extra_images` entry. It
suits a section with a cell table and no useful stain, or a marker that is an
anatomical landmark.

## One small comparison

Blind reviewers compared the engines on four DAPI sections of each kind, each
engine fitting its own transform and warp from the positions alone. That is a
small sample of one stain:

- **Intact forebrain and the frontal end:** elastix then FireANTs looked best
  most often and never worst.
- **Cerebellum and brainstem:** `emlddmm_stack` then a FireANTs warp looked
  best; FireANTs alone was sometimes worst there.
- **Torn sections with missing tissue:** SPOmiAlign on inverted DAPI was
  sometimes best and never worst.
- **Split sections or displaced pieces:** no clear winner. SPOmiAlign could
  balloon or fold the outline off the tissue; FireANTs was never worst.
- **STalign's in-plane transform** was most often the worst of those tried, on
  intact and on torn tissue. The in-plane fit `stalign_plane_search` returns
  with its cutting angles is a separate result.

## Comparing two fits

Fit a second engine and draw both registrations side by side with
`look(registrations={"<section>": <n>, ...})`; keep the better with
`job.write([job.section(name).history[n]])`, or propose both from the library
and write only the one you judged better.

## SPOmiAlign on partial sections

With fit `"both"`, on a partial section or one in displaced pieces, the affine
can shrink and shear the atlas off the tissue
(`examples/spomialign_partial.jpg`). A rigid transform first
(`fit="transform"`, `rigid=true`), then `"warp"`, tended to hold. A rigid fit
keeps the size of the placement it starts from, so the size has to be right
already (`elastix_affine` or `interactive_transform` can set it).

## emlddmm on a dense stack

`emlddmm_stack` fits one smooth 3-D warp to the whole stack at once, so
neighbouring sections inform each other. It suits dense, evenly spaced series
and gives every section a good start. It cannot bend a single section on its
own, so sections often still need a per-section warp after it
(`fireants_syn`, `stalign_lddmm` or `spomialign` fit `"warp"`). Example:
`examples/emlddmm_then_local.jpg`.

## Check it

Look at every section a fit wrote, with the picture the fit returns or a
`look` right after, and zoom on its inner borders. A stack-wide fit writes
every section at once, so it means looking at every section. Keep a fit only
where the overlay is better than before it; `job.section(name).undo()` puts
back the one before, on that section alone.
