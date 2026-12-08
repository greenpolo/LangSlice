---
name: damage-and-masks
description: How and when to mark damaged LangSlice sections with mark_damage, what a mark does inside a fit, and what is not damage (moved pieces, tears, holes). Read it when a section has lost tissue, or has tears, holes or pieces that moved.
---

# Damage and masks

You look at a section's overlay and the atlas draws tissue the section does
not have: a missing hemisphere, a cortex that came off, the bulbs cut away. Or
a fit has squeezed the atlas onto what is left and the surviving borders sit
off their tissue. That is what marks are for.

## What a mark does

`mark_damage` names atlas regions the section has lost. Every fit then leaves
those regions, plus a margin (0.1 mm in an adult mouse brain, scaled to the
atlas's brain size), out of the comparison: the brightness engines paint them
to background in the atlas image, and `spomialign` drops the matches that
fall in them. The tissue that survives drives the fit. Example:
`examples/paint_and_mask.jpg` shows the atlas as the fit sees it before and
after a mark, and the two fits that follow.

The outline of a marked region is still drawn where the atlas has it, over
empty slide.

## What marking changed in tests

- **A large loss, marked before the first fit,** kept the affine honest. Left
  unmarked (most of a cortex, the frontal cortex over the olfactory bulbs, one
  hemisphere), the affine shrank the atlas onto what was left and pulled the
  surviving tissue into the gap. Marking afterwards did not undo that affine;
  putting back the placement from before it (`job.section(name).undo()`) and
  fitting again did.
- **Small losses** (a frayed edge, a nick) did not move a fit.
- **Marking a mostly intact region** took its tissue out of the fit and made
  the affine worse.
- **A coarse mark worked.** When most of a large region is gone, marking the
  whole region on that side (for example `Isocortex:right`) did as well as
  the lost subregions; the part that survives still landed in place. Example:
  `examples/coarse_mark.jpg`.

## Marking the lost regions or fitting only the survivors

`restrict_to` fits only the regions it names. Used on a damaged section in
place of marks, those regions fitted and the rest of the section stayed where
the rough start put it (`examples/exclude_vs_include.jpg`). It suits refining
one region on a section that is otherwise right.

## Masks

A mark names atlas regions; a mask (`make_mask`) names section pixels.
`elastix_affine` and `fireants_syn` leave its pixels under one half out of
the comparison, `emlddmm_stack` weights each pixel by it, and `spomialign`
drops the matches that end where it is under one half. `stalign_lddmm` takes
no mask. STalign (`sorting` `"em"`) and emlddmm also sort every pixel into
tissue, background and artifact on their own, so holes and debris drop out
without a mask.

## Moved pieces, tears and holes

Example of each: `examples/not_damage.jpg`.

- **A piece that moved but is intact** (a flap of cortex folded out, a
  cerebellum lying beside the brainstem) is tissue that can still be placed:
  marking it throws that tissue away. `landmarks` moves it back, or the warp
  takes it when it lies close to its place.
- **A tear inside intact tissue:** a whole-section warp crossed it without
  bending into it.
- **A hole inside intact tissue:** a FireANTs warp pulled the rim in slightly.
  In tests neither a mark nor a mask over the hole fixed that, and both made
  that fit worse.

## Check it

After marking and fitting, look at the section and zoom on the surviving inner
borders (ventricles, hippocampus, fibre tracts); the outline drawn over the
missing part is expected and says nothing about the fit.
