# Tools

Your agent calls these; you never do. See the
[full reference](https://github.com/greenpolo/LangSlice/blob/main/docs/reference/tools.md).

## Look

### `look`

Draws sections, atlas planes and overlays.

### `zoom`

Redraws part of a picture at full resolution.

### `status`

Lists each section's placement.

### `machine`

Shows what is using the GPU, CPU, memory and disk.

### `review_comments`

Reads your Review comments.

## Prepare

### `make_image`

Makes a section image to fit on: blended channels, contrast, cell density.

### `mark_damage`

Marks atlas regions a section has lost.

## Warp by hand

### `section.landmark_warp`

Warps a section by moving points to where they belong.

## Finish

### `submit`

Ends the run and writes the results.

### `export_maps`

Writes region maps.

## Engines

[Elastix](https://elastix.dev),
[FireANTs](https://github.com/rohitrango/FireANTs),
[DeepSlice](https://github.com/PolarBean/DeepSlice),
[STalign](https://github.com/JEFworks-Lab/STalign), SPOmiAlign and
[emlddmm](https://github.com/twardlab/emlddmm) come with LangSlice. The agent
picks which to run.
