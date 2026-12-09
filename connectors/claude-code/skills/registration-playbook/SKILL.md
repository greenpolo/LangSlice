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

## Scripts do the work, MCP tools do the looking

Your MCP tools are the ones you look with (`look`, `zoom`, `set_landmarks`,
`status`) and `submit`. Everything else is in Python scripts on the
LangSlice library, where every tool is a method of the job and the engines run
over many sections and candidate planes at once:

```python
import langslice
from langslice import engines

job = langslice.open_job(r"FOLDER")
sections = job.sections
made = engines.elastix(sections, at=job.atlas.planes([2.1, 2.2, 2.3]))
shown = job.pictures.show(made.pictures())
best = made.best_per_section(lambda p: -abs(p.at_position_mm - 2.2))
planes = [job.section(p.id).placed_at(p.at_position_mm) for p in best]
job.write([*planes, *best])
```

- `langslice.engines` (`elastix`, `fireants`, `spomialign`, `stalign`,
  `emlddmm`, `deepslice`) returns `Proposals`: candidate registrations,
  nothing written. `made.failed` holds each one that gave none with its
  refusal, so one bad section never loses the rest.
- A proposal is a draft. Draw it (`proposal.picture()`, `made.pictures()`),
  open the picture with your file tool or `look` at the section, and write
  only the ones you judged right with `job.write([...])`, one undo step.
  A proposal at a candidate plane writes its transform, not the plane:
  `section.placed_at(mm)` proposes the position. `langslice.engines.elastix`,
  `fireants` and `spomialign` take `mask=`, a `SectionMask` painted where
  tissue is missing (`damage-and-masks`).
- `job.pictures.show(...)` saves pictures; open each `.path` with your file
  tool. A score ranks candidates to look at; the picture decides.
- To fit the whole stack at once (every position, the cutting angles and
  every in-plane map together), `langslice.engines.stackfit` has the pieces in
  torch:
  `job.atlas.sampler(...)` reads the atlas at any points with gradients,
  `StackPlacement` holds the stack's placement and writes it back,
  `StackImages` marks unobserved edges, and `stackfit.losses` has the outline,
  correlation, region-anchor and fold terms. Your loss and loop are your own;
  `help(stackfit)` and the library page show a working one.
- Fits share the machine's engine service: a long script runs as a background
  command, and many candidates in one call cost less than many calls.

## The usual order of the stages

1. **Place.** Each section's position along the slicing axis, the stack's
   cutting angles, and each section's handedness (`placement`).
2. **Mark what is missing.** A section that has lost a large part fits better
   when the lost regions are marked before its first fit (`damage-and-masks`).
3. **In-plane transform.** Fit or set each section's in-plane transform.
4. **Warp.** A deformation per section where it improves on the linear
   placement (`choosing-engines`; `landmarks` for pieces that moved).
5. **Review, then `submit`.**

## Looking is the work

A registration is only as good as the overlays someone looked at. This is the
one part of the work with no shortcut:

- **See every change.** Keep pictures on (`view`) for every fit and every
  transform you set by hand, and look at the overlay before the next step. A
  transform typed in without a picture is a guess; in one run, transforms
  typed in blind for five ventral sections left them 3 to 4 mm off, and
  nothing afterwards pulled them back.
- **Zoom on the inner borders** of every section you change: the overlay of a
  whole section hides misalignments of a few hundred micrometres.
- **When a picture shows a problem, act on it.** A section seen off its
  tissue is fixed, or recorded with `note` as one you could not fix, before
  you go on; never submitted as it looks.
- **When the context fills,** draw fewer sections per picture or smaller
  pictures, not none.
- **Before `submit`,** look at every section's final overlay, as a stack and
  one by one, and zoom on the regions the study cares about. A section is
  done only once its final overlay has been looked at and judged right.

Every fit starts from the section's current registration and refines it; none
of them corrects a large offset. When a fit lands badly, the cause is often an
earlier stage: a wrong position, wrong angles, a mirrored section, or a large
loss left unmarked. Fixing that stage usually does more than retrying the fit
with other settings.

## Judging a fit

- The inner borders of distinct regions tell a good fit from a poor one: the
  hippocampus and dentate gyrus, the anterior commissure, the corpus callosum
  and other fibre tracts, the ventricle walls, cerebellar folia. People judge a
  registration by those. The outer outline is the easy part: a fit can pull it
  onto the tissue edge while the inner borders move away from their tissue,
  and a fit that pushes the outline off the tissue is wrong too.
- Judge every visually distinct structure the section shows, spread across
  it, not the one or two you know best. A white-matter band that stands out
  in the stain, a ventricle, a dark nucleus: each one is a check the fit has
  to pass. In one run the hippocampus and striatum sat right while a plainly
  visible white-matter strip lay off its outline on every section, because
  only those two were ever checked; a wrong cutting angle hid behind them.
- To compare two registrations of a section, draw them side by side with
  `look(registrations={...})` and keep the better by writing its entry of
  `job.section(name).history`.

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

Before `submit`, the final look of "Looking is the work" above: every
section's final overlay, then a zoom on the regions the study cares about,
and a fix or a `note` for each section that is still off.
