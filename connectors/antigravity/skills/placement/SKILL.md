---
name: placement
description: How to place LangSlice sections along the slicing axis, read the stack's cutting angles off the anatomy, test a stack's spacing, start a scan that shows only part of a section, and find sections mounted mirrored. Read it before writing positions or angles, and when a section's borders sit on the wrong anatomy.
---

# Placement

You draw a section's overlay and the atlas borders sit on the wrong anatomy:
the hippocampus drawn where the tissue shows striatum, a section that looks
like its neighbour two places along, tissue lying outside the atlas outline.
That is placement: the section's orientation, its position along the slicing
axis, the stack's cutting angles (pitch and yaw), and where it starts within
its plane. Every later fit builds on it, and no fit repairs it.

## Turn the section onto its plane first

The opening pictures show each section with its atlas plane. A coronal and a
horizontal plane are drawn with the midline down the picture, a horizontal one
nose up. A section that lies a quarter or a half turn from its atlas plane (a
horizontal section scanned with its long axis across, say) is turned with
`interactive_transform`'s `rotate_quarter` before anything else: its sides
(`left`, `right`), its position and every fit read the section as turned.

## Cutting angles

### Two structures give the angle

A flat atlas plane and a tilted one show different company at the same
depth. Where a section shows two structures together that the flat atlas
shows only at different depths, the tilt that brings both into one plane is
the cutting angle. `grep_atlas_view` draws the atlas at trial angles
(`cutting_angles`) with chosen regions outlined, and writes nothing.

Example: `examples/angle_from_anatomy.jpg`, on a mouse atlas cut
horizontally. Flat, the plane at one depth has the hippocampal formation
alone; with the front tilted 10 degrees deeper the striatum has come into
the same plane ahead of it. A section that shows both at once was cut nearer
the second plane, and the tilt at which the atlas first shows both, at the
depth the hippocampus gives, is the angle to write.

Without such a check the angle was close to a guess: runs given no advice
wrote pitches several degrees apart for one and the same stack.

### What the searches add

`stalign_plane_search` gives each section its own pitch, yaw and position;
`emlddmm_plane` fits the whole stack as one volume, suits a dense, evenly
spaced series of whole sections, and takes minutes.

- **Agreement between passes is not the answer.** A search can return the
  same pitch pass after pass and still land a couple of degrees short of the
  plane the stack's own structures give; runs that stopped when two passes
  agreed wrote that shorter angle.
- **Rows at the edge of the search say little.** Rows marked
  `at_search_edge`, and the sections with the least tissue, scattered over
  tens of degrees.
- **Sections from the middle of a whole-brain stack read steadier** than the
  olfactory bulbs or the caudal medulla.

### One hemisphere

With one hemisphere in the picture there is no left-right difference to read,
so yaw is poorly determined and trades against depth. Single-section yaws on
a one-hemisphere stack spread over tens of degrees with no steady sign, so a
yaw written from one of them is a guess. QUINT's authors say the same of
single-hemisphere sections (Yates et al. 2019). On whole sections a yaw earns
its place when the borders fit both hemispheres better with it than without.
Example: `examples/angle_before_after.jpg`.

### One end of the stack disagreeing

The cutting angles belong to the whole stack. When the sections at one end
sit off the atlas at angles the rest fit well, the cause found so far has
been those sections' own positions or starts within the plane. Runs that
changed the stack's pitch to suit the sections at one end lost the fit of
all the others and still left that end off.

## Depth along the stack

An evenly cut series falls on one line: position against section number,
whose slope is the spacing. Two landmarks, one near each end, are enough to
draw that line, and too few to test it.

- **The far end is the weak anchor.** Runs that spaced a stack evenly
  between its first and last landmarks came out about a tenth too wide where
  one of those landmarks lay in the sections hardest to read. Over a few
  dozen sections that is half a millimetre and more.
- **A landmark in the middle tests the line.** Draw the atlas at the depth
  the line gives a mid-stack section, with a fast-changing structure
  outlined, and see whether the section shows it (`grep_atlas_view`). The
  run that checked a mid-stack landmark and rewrote its depths stayed within
  half a millimetre of the reference depths down the whole stack. Example:
  `examples/compare_sheet.jpg`.
- **Fast-changing landmarks, by level:**
  - forebrain: anterior commissure, lateral ventricles, corpus callosum,
    hippocampus
  - diencephalon: fasciculus retroflexus, habenula, mammillothalamic tract
  - midbrain: periaqueductal grey, interpeduncular nucleus, substantia nigra
  - hindbrain: inferior colliculus, fourth ventricle, cerebellar peduncles
- **A doubled step or a section off the line** marks a missing section or a
  wrong position; the ends of a stack are where positions most often go
  wrong. When the filenames hold several numbers, the section number is the
  one that steps along the stack, and it can run backwards. Example:
  `examples/position_vs_index.jpg`.
- **A depth written from the line is a first guess.** Depths written once
  and never looked at again carried their error into every fit after them.

## Scans that show part of a section

A scan can show part of a section: one hemisphere, a block with the hindbrain
cut away, or a field that stops short of the tissue's edge. Each section
starts with its picture centred on the atlas plane, which is right only when
the scan is centred on the whole section. A field that covers less, or sits
to one side, starts at the right size in the wrong place, and a fit refines
its start; it does not search for one.

Scans whose field differs from their neighbours' show it in the stack: a
different pixel size, or tissue that fills a different share of the picture.
On a stack where some scans covered a shorter field than the rest, the runs
that moved each of those sections onto its own anatomy by hand
(`interactive_transform`), in both directions of the plane, looked, and then
fitted ended within a millimetre of the reference. The runs that left them
where the centring put them along one direction ended several times further
off, and reported them as close.

Mark what the scan lacks first (`damage-and-masks`): an unmarked missing
hemisphere pulls the fit towards it.

## DeepSlice

On whole coronal mouse sections, `deepslice_place` (when the job has it) gives
a quick estimate of the whole placement: positions, the stack's cutting angles
and a rough in-plane transform. It reads each section on its own, without the
atlas, and can be noisy. Run without `order`, each section keeps the position
DeepSlice predicts, so a section out of the filename order stands out.
Damaged sections, and those beyond the atlas's ends, throw its estimates off;
`bad_sections` leaves them out of its vote and spacing.

## Mirrored sections

A section mounted mirrored fits at the opposite yaw sign: the plane search on
its own gives it the stack's yaw with the sign reversed, which is telling when
most whole sections share a clear yaw. Flip it with `interactive_transform`,
fit it again and search again: it should now read the stack's sign. Example:
`examples/mirrored_section.jpg`. When the yaws scatter around zero the sign
says nothing; asymmetric anatomy does (a notch or marker cut, a structure on
one side only). On near-symmetric stacks, flipping "the smaller group" did
worse than flipping nothing in tests.

## Check it

After writing positions or angles, look at the overlays along the whole stack
at the new plane: each section's landmarks should sit on their own tissue,
and neighbours should change smoothly. Look hardest at both ends of the
stack and at any section whose scan differs from its neighbours'.
