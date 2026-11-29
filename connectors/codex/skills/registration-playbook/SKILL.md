---
name: registration-playbook
description: How an expert works a LangSlice registration from start to submit. The order of the stages, how to judge a fit, which section and atlas images to fit, and which of the other LangSlice skills covers each topic. Read it before the first tool call of a registration.
---

# Registration playbook

This is how an expert tends to work one brain. The job statement in your first
message says what to do and which tools this job has; this skill and the four
beside it (`placement`, `damage-and-masks`, `landmarks`, `choosing-engines`)
share what earlier runs learned. Use your own judgement wherever the brain in
front of you calls for something else. The example pictures named here open
with your file-reading tool.

## The usual order of the stages

1. **Place.** Each section's position along the slicing axis, the stack's
   cutting angles, and each section's handedness (`placement`).
2. **Mark what is missing.** A section that has lost a large part fits better
   when the lost regions are marked before its first fit (`damage-and-masks`).
3. **In-plane transform.** Fit or set each section's in-plane transform.
4. **Warp.** A deformation per section where it improves on the linear
   placement (`choosing-engines`; `landmarks` for pieces that moved).
5. **Review, then `submit`.**

Every fit starts from the section's current registration and refines it; none
of them corrects a large offset. When a fit lands badly, the cause is often an
earlier stage: a wrong position, wrong angles, a mirrored section, or a large
loss left unmarked. Fixing that stage usually does more than retrying the fit
with other settings.

## Judging a fit

- Judge by the overlay. How closely, and how often, is yours to decide: an
  overview of several sections shows which ones need a closer look.
- The inner borders of distinct regions tell a good fit from a poor one: the
  hippocampus and dentate gyrus, the anterior commissure, the corpus callosum
  and other fibre tracts, the ventricle walls, cerebellar folia. People judge a
  registration by those. The outer outline is the easy part: a fit can pull it
  onto the tissue edge while the inner borders move away from their tissue,
  and a fit that pushes the outline off the tissue is wrong too.
- To compare two registrations of a section, draw them side by side with
  `look(registrations={...})` and keep the better with `restore_registration`.

## Section and atlas images

A brightness-based fit does best when the two images it compares look alike.

- **Atlas image:** `nissl` is the fits' default where the atlas has one. In one
  comparison against human registrations, elastix fits to `template` came out
  worse on DAPI, DAB and Nissl sections and failed more often from a rough
  start (`examples/atlas_image_choice.jpg`). Another atlas or stain may differ.
- **Section image:** `make_image` can make the section look more like the atlas
  image (one channel, contrast, polarity). elastix and FireANTs gave the same
  fit on a stain and on its inverse; SPOmiAlign did not (`choosing-engines`).

## Sections an automatic fit cannot place

Some sections are so torn, folded or mangled that no set of damage marks
describes what is left, and an automatic affine may not land however its
settings change. Setting the transform by hand with `interactive_transform`,
or an engine that sorts out missing tissue itself (`choosing-engines`), can
get further.

## Review

Before `submit`, look over the final overlays as a stack and closely at the
regions the study cares about, and fix what looks off.
