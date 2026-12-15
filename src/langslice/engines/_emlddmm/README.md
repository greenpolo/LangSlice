# emlddmm in LangSlice

emlddmm (Tward et al. 2025, Nat Commun; twardlab/emlddmm @ 9c4dc80 plus our fork's e426ece and
6ff62b0, Apache-2.0) as a script calls it: `langslice.engines.emlddmm(sections, slot_um, ...)`
returns one deformation proposal per section, and `langslice.engines.emlddmm_plane(sections,
slot_um, ...)` the stack's cutting angles and each section's position on them, nothing written;
`job.write` writes the ones the script keeps.

- `api.py`: the calls; `call.py`: one stack fit, checked and built; `plane.py`: the plane fit.
- `settings.py` (constants, `Options`), `stack.py` (the sections read onto the stack's grid),
  `run.py` (the engine's request and its answer read onto each section), `files.py` (the fit's
  readable files and pictures), `landing.py` (each section's proposal).
- `engine.py`: the emlddmm calls, in LangSlice's process, imported when a call runs.
- emlddmm itself is vendored: `src/langslice/_vendor/emlddmm/emlddmm.py` is the fork's file
  (SliceBench's `comparators/src/emlddmm_fix`), with its `LICENSE` and `NOTICE`. Its header
  names the upstream commit and our two commits, and the changes LangSlice made to import it
  on numpy 2 and torch 2 in its own process: IPython's `display` is imported only when IPython
  is installed (it shows figures in a notebook, and the fits draw none), the print at import
  is gone (it wrote to LangSlice's stdout), `emlddmm(energy_callback=f)` calls `f(iteration, row)`
  with each row it adds to `Esave`, and `printing_to(lines)` keeps what the module prints on
  the calling thread in a list. Nothing else of the file is changed.
- The atlas image is read from BrainGlobe in LangSlice's process at 50 um
  (`../_shared/atlas_average.py`, kept in the core's atlas cache).

## The plane fit

`emlddmm_plane(sections, slot_um, section_image="preprocessed", atlas_image="nissl",
iterations=100)`: emlddmm's own slice-matching fit of the stack with the plane free
(`lock_slice_axis` off) and no warp, from the sections' written placements, at the published
example's `a` and warp freedom. The 3-D affine it ends at is read as the stack's cutting angles
and each section's position on them: one position proposal per section, held at that plane
(`at_position_mm`, `at_angles`, one pair for the stack); `job.write(proposals,
angles=proposals[0].at_angles)` keeps it. A gradient descent that ends where it began measured
nothing: fits from angles either side that end together are the answer.

## The call

`emlddmm(sections, slot_um, section_image="preprocessed", extra_images=(), atlas_image="nissl", mask=None,
kernel_um=500.0, warp_freedom=10000.0, iterations=100, match_sd=None, background_sd=None,
artifact_sd=None, background_mean=None, artifact_mean=None, fit="warp", out_of_plane=False,
plane="held")`:
the joint fit of the placed sections at their written transforms, on the stack's current plane
(`lock_slice_axis`, `out_of_plane=False`, slice matching), one fit over the whole stack. With
`fit="warp"` each section's proposal is its cut of the one 3-D warp; with `fit="transform"` the
fit is each section's rigid motion (`A2d`) alone, proposed as its transform (folded into the
deformation of a section that holds one); with `fit="both"` the motions and the warp are fitted
together and the whole map is the deformation. `out_of_plane=True` sets emlddmm's
`out_of_plane`, so the warp may move points along the slicing axis; each section keeps its
in-plane part and `meta` records the largest bend off its plane (`off_plane_um`).
`plane="free"` (with `fit="both"`) also frees the stack's plane (`lock_slice_axis` off): the
plane is read as in the plane fit and each section's warped points are projected onto its plane
there, a deformation held at the plane with the section's position; write them with
`angles=proposals[0].at_angles`. A section left out of the stack or whose answer
is frozen is in the answer's `.failed`. `kernel_um` is emlddmm's `a`; `iterations` are
the 200 um scale's steps (the 100 and 50 um scales take half and a quarter, the published
[100, 50, 25]); `match_sd`, `background_sd`, `artifact_sd`, `background_mean` and
`artifact_mean` set the five starting points (None: emlddmm's own). It needs nothing beyond LangSlice's own
dependencies. `Options` (its defaults): `device` `auto` (the GPU when torch sees one, else the
CPU), `dtype` `float32` (a GeForce GPU runs `float64` many times slower), `section_um` 58.88 (the example's pixel), `section_weight` `gap`,
`memory_limit_gb` 24. A fit runs on torch's own thread count; on the GPU it takes a slot of the
machine's GPU queue (`LANGSLICE_GPU_SLOTS` fits at once, else the GPU's memory over 2 GB).

`slot_um` has no default: the section thickness, or about half the interval between
neighbours, once the order and rough positions are right. The call is refused `BAD_ARGUMENT`
when slots x rows x columns (the grid is the union of the slides' footprints, so slide size
counts) x 0.4 GB per million voxels (half that in float32) is over `memory_limit_gb`, naming the slot spacing
that would fit; two sections in one slot is `BAD_ARGUMENT`. Sections whose planes differ by under
1 degree (an imported placement's rounding) count as one stack. The borrowed Nissl
`ccfv3augmented_nissl` is built as LangSlice builds it (the augmented template on the atlas
grid, 0.35 mm AP offset, zero outside the brain).

The stack affine's step (`eA`) is the published mouse example's, times the section weight over
the slot spacing, times the atlas box's spread over the example's (`atlas_step_scale`: volume
times the sum of the squared extents, Allen CCFv3 13.2 x 8.0 x 11.4 mm being 1). emlddmm divides
the step by a metric summed over the atlas's voxel positions, so without that factor the plane
barely moves on a larger atlas (about 87 times smaller a turn on the Waxholm rat).

Inputs: the section image named by `section_image`, grey, as it is in [0, 1], with each
`extra_images` image as one more channel (background 1 on a white slide, 0 on a black one) at
58.88 um, resampled through the section's current registration; the atlas image at 50 um over
its mean; marked damage (with the native margin) and everything outside the image get weight 0;
each section weighs as the gap it stands for (`section_weight`).

## Checked (2026-10-19)

Carey 04-0180 (copied jobs), GPU.
Five sections, default iterations, 34 s: on s0154 (right cortex split off the midbrain) an exact
landmark warp survives the fit (its landmarks 4 um from their atlas points before, median 33 um
after); without it the fit takes the same points from 229 to 113 um. The whole 20-section stack
(125 s): 46 um with the landmark warp, 229 to 122 um without.

## Limits (the engine's own)

Takes a section mask as soft weights (`mask=`, multiplied into `W0`). Estimates its own three-class sorting,
saved with each deformation. One smooth 3-D warp for the stack, no per-section bends; needs
dense, evenly spaced sections. Brightness: the channel as it is, 0-1.
