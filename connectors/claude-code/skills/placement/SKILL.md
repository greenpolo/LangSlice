---
name: placement
description: How to place LangSlice sections along the slicing axis, estimate the stack's cutting angles, and find sections mounted mirrored. Read it when placing sections or when a section's borders fit one hemisphere and miss the other.
---

# Placement

You draw a section's overlay and the atlas borders sit on the wrong anatomy:
the hippocampus drawn where the tissue shows striatum, one hemisphere fitting
while the other misses, or a section that looks like its neighbour two places
along. That is placement: each section's position along the slicing axis, the
stack's cutting angles (pitch and yaw), and its handedness. Every later fit
builds on it, so a placement is judged by looking at the section on the
written plane, never from numbers alone.

## Orientation first

The opening pictures show each section with its atlas plane. A coronal and a
horizontal plane are drawn with the midline down the picture, a horizontal one
nose up. A section that lies a quarter or a half turn from its atlas plane (a
horizontal section scanned with its long axis across, say) is turned with
`interactive_transform`'s `rotate_quarter` before anything else: its sides
(`left`, `right`), its position and every fit read the section as turned.

## Positions

- **The filenames usually give the cutting order.** When a name holds several
  numbers (an image id, then `s0132`), the section number is the one that
  steps along the stack, and it can run backwards. The anatomy overrules the
  filenames when the two disagree.
- **Positions against file numbers.** Once sections have first positions (from
  `deepslice_place` or by eye), list each beside the section number in its
  filename. Real stacks tend to fall on one line: its slope is the spacing, a
  doubled step marks a missing section, and a section far off the line is the
  one to look at again. The ends of the stack are where positions most often
  go wrong. A robust line (one that ignores the sections far off it) is not
  dragged by outliers the way a least-squares fit is. When the sections do not
  fall on any line, the filenames may follow slides or carry another number
  (an image id, a date). Example: `examples/position_vs_index.jpg`.
- **Fast-changing landmarks settle a doubtful position.** Draw the borders of
  structures that change quickly along the axis at the candidate plane and at
  planes either side, and see where each landmark sits on its own tissue.
  `grep_atlas_view` draws the atlas at several positions with chosen regions
  highlighted; to see them on the section, write the candidate position, look,
  and put it back. Example: `examples/compare_sheet.jpg`. Landmarks by level:
  - forebrain: anterior commissure, lateral ventricles, corpus callosum,
    hippocampus
  - diencephalon: fasciculus retroflexus, habenula, mammillothalamic tract
  - midbrain: periaqueductal grey, interpeduncular nucleus, substantia nigra
  - hindbrain: inferior colliculus, fourth ventricle, cerebellar peduncles

  On faint sections where no landmark shows, moves made on a guess took good
  positions away in tests.

## DeepSlice

On whole coronal mouse sections, `deepslice_place` (when the job has it) gives
a quick estimate of the whole placement: positions, the stack's cutting angles
and a rough in-plane transform. It reads each section on its own, without the
atlas, and can be noisy.

- **Order problems.** Run without `order`, each section keeps the position
  DeepSlice predicts, so a section that falls out of the filename order stands
  out. With `order`, it keeps that order and spaces the sections evenly.
- **A first cutting angle.** It votes one pitch and yaw for the whole stack.
  It cannot see a mirrored section, but the reply lists each section's own
  angles, so one with the opposite yaw sign shows.
- **A first transform** on intact sections; it is poor on damaged ones.

Damaged sections, and those beyond the atlas's ends (the tip of the bulbs, the
caudal medulla), throw its estimates off; `bad_sections` leaves them out of
its vote and spacing (sections with marked damage are left out by default).
`write` chooses which parts land: an empty list only shows the proposal.

## Cutting angles

A left-right difference that no in-plane setting removes (the borders fit one
hemisphere and miss the other) is a cutting angle. `stalign_plane_search` and
`emlddmm_plane` estimate it from sections; the olfactory bulbs and the caudal
medulla read wrong on their own, so sections from the middle of the stack give
a steadier answer. Either search can land short of the true angle in one pass:
search again from the written angles until consecutive passes agree.

`emlddmm_plane` fits the whole stack as one volume, so it suits a dense,
evenly spaced series of whole sections and takes minutes. Passes that agree
are evidence only when the angle moved to get there: on one sparse
hemisphere stack it came back within half a degree of wherever it started,
from starts ten degrees apart, which says nothing about the angle.

Small angles are hard to tell from noise. An angle earns its place when the
borders fit both hemispheres better with it than without; small yaws that flip
sign from pass to pass are noise. Example: `examples/angle_before_after.jpg`.

- **One end of the stack disagreeing is rarely an angle.** The cutting angles
  belong to the whole stack. When the sections at one end sit off the atlas
  at angles the rest fit well, look first at those sections' own positions
  and in-plane starts. In one hemisphere stack, runs that flattened the pitch
  to suit the twelve ventral sections lost the fit of the other twenty-four
  and still left the ventral ones off; the people who registered that brain
  used one plane for all of it.
- **One hemisphere.** With one hemisphere in the picture there is no
  left-right difference to read, so yaw is poorly determined and trades
  against depth. In that stack the plane search's yaw for single sections ran
  from -22 to +16 degrees with no steady sign, while its pitch on the
  well-covered sections agreed from pass to pass and rows marked
  `at_search_edge` did not. QUINT's authors say the same of single-hemisphere
  sections (Yates et al. 2019).

## Partial and cropped scans

A scan can show part of a section: one hemisphere, a block with the hindbrain
cut away, or a field that stops short of the tissue's edge. Each section
starts with its picture centred on the atlas plane, which is right only when
the scan is centred on the whole section. A field that covers less, or sits
to one side, starts at the right size in the wrong place, and a fit refines
its start; it does not search for one (`registration-playbook`).

When some scans cover a smaller field than their neighbours (their pixel
sizes or the tissue's share of the picture change along the stack), those
sections need an in-plane start of their own: mark what the scan lacks
(`damage-and-masks`), move the section onto its anatomy with
`interactive_transform`, look, then fit. In the hemisphere stack above, the
ventral scans covered a shorter field than the rest. A run that left them
centred ended with them 2 to 3 mm off along the section and reported them as
close; the run that set each one by hand came nearest.

## Mirrored sections

A section mounted mirrored fits at the opposite yaw sign: the plane search on
its own gives it the stack's yaw with the sign reversed, which is telling when
most sections share a clear yaw. Flip it with `interactive_transform`, fit it
again and search again: it should now read the stack's sign. Example:
`examples/mirrored_section.jpg`.

When the yaws scatter around zero, the sign says nothing; asymmetric anatomy
does (a notch or marker cut, an asymmetric tear, a structure on one side
only). On near-symmetric stacks, flipping "the smaller group" did worse than
flipping nothing in tests.

## Check it

After writing positions or angles, look at the overlays along the whole stack
at the new plane: each section's landmarks should sit on their own tissue,
and neighbours should change smoothly. Zoom where a landmark is close, and
look again at both ends of the stack.
