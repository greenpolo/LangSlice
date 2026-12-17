# napari

LangSlice writes each section's image with its atlas regions as an OME-Zarr
image that [napari](https://napari.org) opens, the regions as a label layer.

## Export

**Export ‣ napari OME-Zarr (.ome.zarr)** on **Review & export** writes one
image per section, `brains/<brain>/exports/napari/<section>.ome.zarr`. From
Python, `job.export("napari")` writes the same files.

## Open a section

1. Install the reader beside napari:

   ```bash
   pip install napari-ome-zarr
   ```

2. Drag the section's `.ome.zarr` folder onto napari.
3. Tick the eye of the `regions` layer to show it.

Hover over the section: the status bar names the region under the pointer
(its atlas `id`, `acronym`, `name` and `hemisphere`). Each region on each
side is one label in its atlas colour.

The image is the section's image file as stored, at full resolution up to
8,192 pixels on its longer side; a larger slide is written at the pyramid
level that fits, and the finished note says so. The scale is in
micrometres.

In Python, the label layer is `labels/regions` of the store; its
`image-label` properties give each value's atlas id. For the atlas id of
every pixel as a TIFF, ask your agent for region maps.
