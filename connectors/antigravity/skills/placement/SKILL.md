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
its plane. Every later fit builds on it and none repairs it, so a placement
is settled by looking at sections on the written plane, closely, and never
from a tool's numbers alone.

## Turn the section onto its plane first

The opening pictures show each section with its atlas plane. A coronal and a
horizontal plane are drawn with the midline down the picture, a horizontal one
nose up. A section that lies a quarter or a half turn from its atlas plane (a
horizontal section scanned with its long axis across, say) is turned with
`interactive_transform`'s `rotate_quarter` before anything else: its sides
(`left`, `right`), its position and every fit read the section as turned.

## Cutting angles

### A tilted section shows two depths at once

A section cut at an angle to the atlas passes through different depths in
different parts of it. Find the depth that matches one part of the section
and the depth that matches a part far from it, and the difference between
them across the distance between those parts is the tilt. `grep_atlas_view`
draws the atlas at several depths and trial angles (`cutting_angles`) with
chosen regions outlined, and writes nothing, so candidate planes can be laid
beside the section until one shows what the section shows everywhere at once.

Example: `examples/angle_from_anatomy.jpg`, on a coronal mouse atlas. Flat,
the plane where the anterior commissure crosses the midline has no dentate
gyrus, and the plane where the dentate gyrus has begun has no commissure.
Tilted with its top edge further back, one plane holds both. A section
showing both was cut on that tilt. The same reading works in any plane and
along either angle: compare the front with the back for pitch on a horizontal
stack, the top with the bottom on a coronal one, the left with the right for
yaw.

Structures that change quickly along the slicing axis make the reading
sharp; the depth lists under *Depth along the stack* name some. Read the
angle on several sections along the stack: it belongs to the whole stack, so
sections that read it differently are telling you something about their own
positions.

### What the searches add

`stalign_plane_search` gives each section its own pitch, yaw and position;
`emlddmm_plane` fits the whole stack as one volume, suits a dense, evenly
spaced series of whole sections, and takes minutes.

- **Passes that agree show a stable search, not a right one.** A search can
  return the same angle pass after pass and still sit off the plane the
  stack's own structures give. Its answer is a candidate to draw and compare
  against the anatomy.
- **Rows at the edge of the search say little.** Rows marked
  `at_search_edge`, and the sections with the least tissue, scattered the
  most in tests.
- **Sections from the middle of a whole-brain stack read steadier** than the
  olfactory bulbs or the caudal medulla.
- **`emlddmm_plane` coming back at its starting angle** is no evidence that
  the start was right; it has stopped there on sparse and one-hemisphere
  stacks from starts far apart.

Runs given no placement advice wrote pitches several degrees apart for one
and the same stack, so an angle nobody checked against the anatomy is close
to a guess.

### One hemisphere

With one hemisphere in the picture there is no left-right difference to read,
so yaw is poorly determined and trades against depth. Single-section yaws on
one-hemisphere stacks spread widely with no steady sign. QUINT's authors say
the same of single-hemisphere sections (Yates et al. 2019). On whole sections
a yaw earns its place when the borders fit both hemispheres better with it
than without. Example: `examples/angle_before_after.jpg`.

### One end of the stack disagreeing

The cutting angles belong to the whole stack. When the sections at one end
sit off the atlas at angles the rest fit well, the causes found so far have
been those sections' own depths or their starts within the plane. Runs that
changed the stack's angle to suit one end lost the fit of the rest and still
left that end off. Look at that end's depths and starts before the angle.

## Depth along the stack

An evenly cut series falls near one line: depth against section number,
whose slope is the spacing. Two landmarks, one near each end, are enough to
draw that line and too few to test it.

- **An end anchor can be the weak one.** When a landmark sits in sections
  that are hard to read (damaged, cropped, faint), a small misreading there
  tilts the whole line, and the error grows section by section away from
  the good anchor.
- **Landmarks in the middle test the line.** Draw the atlas at the depth the
  line gives a mid-stack section, with a fast-changing structure outlined,
  and compare it with the section. A run that checked mid-stack landmarks and
  rewrote its depths stayed close to the reference depths down the whole
  stack; runs that wrote one line and never checked it carried its drift into
  every fit. Example: `examples/compare_sheet.jpg`.
- **Fast-changing landmarks, by level:**
  - forebrain: anterior commissure, lateral ventricles, corpus callosum,
    hippocampus
  - diencephalon: fasciculus retroflexus, habenula, mammillothalamic tract
  - midbrain: periaqueductal grey, interpeduncular nucleus, substantia nigra
  - hindbrain: inferior colliculus, fourth ventricle, cerebellar peduncles
- **A doubled step or a section off the line** marks a missing section or a
  wrong depth; the ends of a stack are where depths most often go wrong.
  When the filenames hold several numbers, the section number is the one
  that steps along the stack, and it can run backwards. Example:
  `examples/position_vs_index.jpg`.
- **A depth is revisited when a fit argues with it.** A fit that has to slide,
  stretch or shear a section far to make it match, or a section whose
  neighbours look more like it than its own atlas plane does, is evidence
  about depth as much as about the fit.

## Scans that show part of a section

A scan can show part of a section: one hemisphere, a block with the hindbrain
cut away, or a field that stops short of the tissue's edge. Each section
starts with its picture centred on the atlas plane, which is right only when
the scan is centred on the whole section. A field that covers less, or sits
to one side, starts at the right size in the wrong place, and a fit refines
its start; it does not search for one.

Scans whose field differs from their neighbours' show it in the stack: a
different pixel size, or tissue that fills a different share of the picture.
In tests, the runs that moved each such section onto its own anatomy by hand
(`interactive_transform`), along both directions of the plane, looked, and
then fitted came out far closer than the runs that only moved them sideways,
or noticed the crop and fitted from the centred start; those reported them as
close and were not.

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

## Look at every section before you trust a placement

Placement errors hide in whole-section views. A section drawn small fits its
outline well enough to pass while its inner borders sit a millimetre off, and
runs that judged at that size wrote "plausible" and "roughly right" about
sections that were far off.

- **Zoom on the landmarks.** For each section, zoom on the structures that
  set its depth and angle and see whether their borders sit on their own
  tissue: cell layers, fibre tracts, ventricles, the edges of grey matter.
  Pictures take a `resolution`; ask for one large enough that those borders
  are clearly visible.
- **Say what you see.** Before calling a section placed, name which borders
  lie on their tissue and which do not. "Hard to judge at this scale" means
  zoom in, not move on.
- **Look along the stack.** Neighbours should change smoothly. Look hardest
  at both ends of the stack, at sections whose scan differs from their
  neighbours', and at any section a fit had to move far.
- **Look again after every change** to positions or angles: a change made for
  one section moves every section it applies to.
