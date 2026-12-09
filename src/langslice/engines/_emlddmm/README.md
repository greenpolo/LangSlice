# emlddmm as LangSlice tools

A LangSlice engine (`docs/developers/plugins.md` in LangSlice) that offers emlddmm (Tward et al. 2025,
Nat Commun; twardlab/emlddmm @ 9c4dc80 plus our fork's e426ece and 6ff62b0, Apache-2.0) to the
registration agent as two tools. The slot spacing is an argument of the agent's, not a plugin
setting.

- `plugin.py`: the adapter (binds the tools its rows of the tool table declare, and the two handlers).
- `settings.py` (constants, options), `declarations.py` (the descriptions and stubs the model sees),
  `stack.py` (the sections read onto the stack's grid), `run.py` (the engine's request and its answer
  read onto each section), `files.py` (the call's readable files and pictures), `landing.py` (the
  stack's fit written, as background work).
- `engine.py`: the emlddmm calls, in LangSlice's process, imported when a tool runs.
- emlddmm itself is vendored: `src/langslice/_vendor/emlddmm/emlddmm.py` is the fork's file
  (SliceBench's `comparators/src/emlddmm_fix`), with its `LICENSE` and `NOTICE`. Its header
  names the upstream commit and our two commits, and the changes LangSlice made to import it
  on numpy 2 and torch 2 in its own process: IPython's `display` is imported only when IPython
  is installed (it shows figures in a notebook, and the fits draw none), the print at import
  is gone (it wrote to LangSlice's stdout), `emlddmm(energy_callback=f)` calls `f(iteration, row)`
  with each row it adds to `Esave`, and `printing_to(lines)` keeps what the module prints on
  the calling thread in a list. Nothing else of the file is changed. The energy
  record is taken through the callback, and what it prints during a fit goes to the call's `log.txt`.
- The atlas image is read from BrainGlobe in LangSlice's process at 50 um
  (`../_atlas_average.py`, kept in the core's atlas cache).

## Use

Its tools are on in every job; `--disabled` switches one off. Its options are the entry of the job's `plugin_config`
under `langslice.engines._emlddmm.plugin:tools`.
It needs
nothing beyond LangSlice's own dependencies. Options (`--plugin-config`): `device` (`auto`: the
GPU when torch sees one, else the CPU), `dtype` (`float64`), `section_um` (58.88, the example's
pixel), `section_weight` (`gap`, or a thickness in um), `memory_limit_gb` (24). A fit runs on
torch's own thread count. A fit on the GPU takes a slot of the machine's GPU queue through
the plugin API's `gpu_turn`, as STalign's, SPOmiAlign's and LangSlice's own GPU fits do
(`LANGSLICE_GPU_SLOTS` fits at once, else the GPU's memory over 2 GB).

## The tools

- **`emlddmm_stack`** (write, Nonlinear, background; arguments `sections`, `slot_um`,
  `section_image`, `extra_images`, `atlas_image`, `mask`, `kernel_um`, `fit`, `warp_freedom`, `iterations`, `sorting`, `view`;
  `kernel_um` is emlddmm's `a` (500), `fit` `"transform"`, `"warp"` or `"both"` (default),
  `iterations` the 200 um scale's steps (100; the 100 and 50 um scales take half and a
  quarter, the published [100, 50, 25]), `sorting` the five starting points, no `method` or
  `artifact`):
  the joint fit of the placed sections on the stack's current plane (`lock_slice_axis`,
  `out_of_plane=False`, slice matching), one piece of background work over the whole stack (every
  section in it is `BUSY` until it lands), one undo step. Per section: a transform and
  its cut of the warp; a section that holds a deformation, or whose affine is frozen, keeps its
  transform and gets the rigid change folded into its deformation; a section with a frozen
  deformation is fitted for the stack but not written. The start reply names the work, the stack
  size, sections left out, sections that will not get a transform, the largest snap to a slot and
  the device. The notice names the sections not (fully) written with the reason, the sections with
  warp flags and the energy file (or says it was not captured), and the overlays of up to four
  written sections (flagged first, then most moved) with how far each moved. Everything per
  section is in `sections.csv`. A deformation keeps the call's `settings` as its step's and
  what the plugin chose (the stack, the slots, emlddmm's per-scale configuration) as the
  record's `engine.native_parameters`; a section read through the deformation it held is
  written with `start="current"`, keeping its chain.
- **`emlddmm_plane`** (read, Positioning, task `angles`; arguments `sections`, `slot_um`,
  `section_image`, `atlas_image`, `iterations`, `view`): the same stack with the plane free and no warp
  (`lock_slice_axis` false, warp never started, `up_vector` as published). Proposes pitch, yaw and
  every section's position (one scale and shift for the stack), with each section's residual turn
  and shift beyond the stack's median. Writes nothing. Pictures: the overlays of up to four
  sections drawn at the proposed plane. When pitch and yaw both moved less than 0.25 deg from
  their start, the reply's `warning` (`STILL`) says the call measured nothing and asks for runs
  from starts either side.

The stack affine's step (`eA`) is the published mouse example's, times the section weight
over the slot spacing, times the atlas box's spread over the example's (`atlas_step_scale`:
volume times the sum of the squared extents, Allen CCFv3 13.2 x 8.0 x 11.4 mm being 1).
emlddmm divides the step by a metric summed over the atlas's voxel positions, so without
that factor the plane barely moves on a larger atlas (about 87 times smaller a turn on the
Waxholm rat).

`slot_um` has no default; the description tells the agent to get the order and rough positions
right, then set it to the section thickness or about half the interval between neighbours. The
call is refused `BAD_ARGUMENT` when slots x rows x columns (the grid is the union of the slides'
footprints, so slide size counts) x 0.4 GB per million voxels (float64) is over `memory_limit_gb`,
naming the slot spacing that would fit; two sections in one slot is `BAD_ARGUMENT`. Sections whose
planes differ by under 1 degree (an imported placement's rounding) count as one stack; the largest
tilt is kept in `settings.json`. The borrowed Nissl `ccfv3augmented_nissl` is built
as LangSlice builds it (the augmented template on the atlas grid, 0.35 mm AP offset, zero outside
the brain).

Inputs, as `plugin.py`'s module text says: the section image named by `section_image` (default `preprocessed`), grey, as it is in [0, 1], with each `extra_images` image as one more channel (background 1 on a white slide, 0 on a black one) at 58.88 um, resampled through the section's current registration; the atlas image at 50 um over its
mean; marked damage (with the native margin) and everything outside the image get weight 0; each
section weighs as the gap it stands for (`section_weight`).

## Job files (never put into the agent's context)

`plugins/<tool>/calls/NNNN_stack/` (or `NNNN_plane/`): `settings.json` (asked, chosen, plugin options, what emlddmm
chose, whether its energy was captured, device, peak GPU memory, seconds), `sections.csv` (stack), `A.json`, `energy.csv`
and `energy.png`, `images/` (each section as the engine saw it, its final sorting and the atlas
under the fit), `weights.npz`, `log.txt` (what emlddmm printed).

## Checked (2026-10-19)

Carey 04-0180 (copied jobs), GPU.
Five sections, default iterations, 34 s: on s0154 (right cortex split off the midbrain) an exact
landmark warp survives the fit (its landmarks 4 um from their atlas points before, median 33 um
after); without it the fit takes the same points from 229 to 113 um. The whole 20-section stack
(125 s): 46 um with the landmark warp, 229 to 122 um without.

## Limits (the engine's own)

Takes a section mask as soft weights (`W0 *= weights`). Estimates its own three-class sorting, saved with each deformation it writes. One smooth 3-D warp for the stack, no per-section bends; needs dense, evenly spaced sections. Brightness: the channel as it is, 0-1.

