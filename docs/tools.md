# Tools

Your agent calls these, not you. It does the rest of the work (placing,
aligning, warping) in Python scripts on LangSlice's library. Every run has
every tool; to keep the agent off one, say so in the instructions. Each
argument is in the
[full reference](https://github.com/greenpolo/LangSlice/blob/main/docs/reference/tools.md).

## Look

These change nothing.

### `look`

Draws sections, atlas planes, sections with atlas borders, and the stack
along the cutting axis.

### `zoom`

Redraws part of a picture at the full detail of your image file.

### `status`

Lists each section's placement and what the run may change.

### `machine`

Shows which jobs are using the GPU, processors, memory and disks.

### `review_comments`

Reads your Review boxes and comments, drawn on their sections.

## Prepare

### `make_image`

Makes a section image to look at or fit on: blended channels, more contrast,
less noise, inverted, or your cells' density.

### `mark_damage`

Records atlas regions a section has lost. `stalign`, `emlddmm`, `emlddmm_plane` and `spomialign` leave them out; `stalign_plane`, `stalign_3d` and `register` only when given a mask.

## Warp by hand

For deformable registration.

### `set_landmarks`, `landmark_triangulation`

Matching points on the atlas and the section, applied as a warp the way
VisuAlign does. They move tissue too far off for an automatic fit.

## Finish

### `submit`

Ends the run and writes the results.

### `export_maps`

Writes the region and coordinate maps. Command line and Python only.

## Engines

Published methods that come with LangSlice and run in its process. A script
calls them and writes what they propose into the job.

- [Elastix](https://elastix.dev): refines in-plane alignment.
- [FireANTs](https://github.com/rohitrango/FireANTs), on the GPU when there
  is one: SyN (ANTs' deformable method) or Greedy bends the atlas onto a
  section; its affine refines in-plane alignment.
- [DeepSlice](https://github.com/PolarBean/DeepSlice): places mouse coronal
  sections and proposes the stack's cutting angles.
- [STalign](https://github.com/JEFworks-Lab/STalign): fits the atlas onto
  sections from one image or several (a stain and a cell density, say),
  optionally refitting the affine or pulled by landmarks, and searches each
  section's plane.
- SPOmiAlign: registers sections by matched features.
- [emlddmm](https://github.com/twardlab/emlddmm): fits the whole stack at
  once from one image or several (each section's rigid motion, the warp, or
  both), and estimates the stack's cutting angles and positions.
