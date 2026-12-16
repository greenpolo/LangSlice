# Tools

The registration agent looks through these tools and does the rest of the
work (placing, aligning and warping sections) in Python scripts on
LangSlice's library; your agent calls them, not you. Every run has every
tool: to keep the agent from one, say so in the instructions. Every argument
is in the
[full reference](https://github.com/greenpolo/LangSlice/blob/main/docs/reference/tools.md).

## Look

In every run. These draw and read; they change nothing.

### `look`

Draws sections, atlas planes, the section with the atlas borders on it, and
the stack laid out along the cutting axis.

### `zoom`

Draws part of an earlier picture again, at the full detail of your image file.

### `status`

Lists each section's placement and what the run may change.

### `machine`

Says what the computer is busy with: the GPU, processors, memory and disks,
and which jobs use them.

### `review_comments`

Reads the boxes and comments you left in the LangSlice window's Review, each
drawn on its section.

## Prepare

In every run.

### `make_image`

Makes a version of a section to look at and fit: a blend of channels, more
contrast, less noise, inverted, or the density of your segmented cells.

### `mark_damage`

Records atlas regions a section has lost. `stalign`, `emlddmm`, `emlddmm_plane` and `spomialign` leave them out; `stalign_plane` and `stalign_3d` do not; `register` does when given a mask.

## Warp by hand

When the agent fits warps, on top of the alignment.

### `set_landmarks`, `landmark_triangulation`

Pairs of matching points on the atlas and the section, applied as a warp as
VisuAlign does. They move tissue that lies too far off for an automatic fit.

## Finish

### `submit`

Ends the run and writes the results.

### `export_maps`

Writes the region and coordinate maps. From the command line and Python only.

## Engines

Published methods a script calls, all run in LangSlice's own process, each
returning proposals the script writes into the job. Every engine comes with
LangSlice; none needs a further install.

- [Elastix](https://elastix.dev): refines a section's in-plane alignment.
- [FireANTs](https://github.com/rohitrango/FireANTs), on the graphics card
  when there is one: SyN, the deformable method of ANTs, or Greedy bends the
  atlas onto a section, and its affine refines a section's in-plane alignment.
- [DeepSlice](https://github.com/PolarBean/DeepSlice): places mouse coronal
  sections and proposes the stack's cutting angles.
- [STalign](https://github.com/JEFworks-Lab/STalign): fits the atlas onto
  sections, on one section image or several together (a stain and a cell
  density, for example), with or without refitting the affine and pulled by
  landmark pairs if asked, and searches each section's plane.
- SPOmiAlign: registers sections by matched features.
- [emlddmm](https://github.com/twardlab/emlddmm): fits the whole stack to the
  atlas at once, on one section image or several together (each section's
  rigid motion, the warp, or both), and estimates the stack's cutting angles
  and positions.
