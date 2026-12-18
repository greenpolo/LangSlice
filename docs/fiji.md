# Fiji

LangSlice writes each section's atlas regions as an ImageJ ROI set, which
Fiji's ROI Manager opens over the section's image.

## Export

**Export ‣ Fiji ROI sets (.zip)** on **Review & export** writes one ROI set
per section, `brains/<brain>/exports/fiji/<section>.zip`. From Python,
`job.export("fiji")` writes the same files.

## Open the regions

1. In Fiji, open the section's image file (the one the brain lists; for a
   slide, its OME-TIFF in the project's `converted/` folder, at full
   resolution).
2. Drag the section's `.zip` onto Fiji, or **ROI Manager ‣ More ‣ Open**.
3. **Show All** in the ROI Manager draws them.

Each region of each hemisphere is one ROI named `Left: <acronym>` or
`Right: <acronym>`, outlined in the atlas colour. A region and each of its
subregions are all there, each region before its subregions, so any can be
measured (**Measure** in the ROI Manager). Each ROI also carries its atlas
`id`, `parent_id`, `acronym`, `name` and `hemisphere` as ROI properties.

The outlines are traced per hemisphere on the image LangSlice registered,
warp included, and scaled to the image's full resolution, as the
[QuPath](qupath.md) export's are over both hemispheres.
