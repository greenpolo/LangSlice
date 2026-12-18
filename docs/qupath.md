# QuPath

LangSlice reads the images of a [QuPath](https://qupath.github.io) project
and writes each section's atlas regions into a QuPath project the way
[ABBA](abba.md) does, so QuPath's ABBA extension puts them on the images as
annotations and [BraiAn](https://silvalab.codeberg.page/BraiAn/) counts cells
in them.

## Bring a QuPath project in

Choose **Add images** and select its `project.qpproj`, or **Add a folder** and
choose the QuPath project's folder (or give it to `langslice project FOLDER
add`). Each image becomes a section: the series QuPath shows of a file that
holds several, at the pixel size set in QuPath (the **Image** tab's pixel
width). LangSlice converts each image into an OME-TIFF in the project's
`converted/` folder, as it does a slide
([Tutorial](register.md#prepare-the-images)); the QuPath project and its
images stay as they are. **Make brains** puts the images of one QuPath
project in one brain named after its folder. An image that is not a file on
this computer (an OMERO image), was rotated or cropped in QuPath, or whose
file is missing is left out, with the reason.

## Send the regions to QuPath

Once a brain is checked, choose **Export ‣ QuPath project (.qpproj)** on
**Review & export** with the brain shown, or ask your agent. From Python,
`job.export("qupath")` writes the same files.

- A section that came from a QuPath project goes back into that project,
  beside the image's own data.
- Any other section goes into a QuPath project of its own,
  `exports/qupath/project.qpproj` in the brain's folder (in the project,
  `brains/<brain>/`), whose images are the section files.

The files are the ones ABBA's **Export registrations to QuPath project**
writes, named after the atlas as ABBA names it, `<atlas>@<version>` (for
example `allen_mouse_25um@1.2`; the export's note names it):

- `<atlas>-Ontology.json` beside `project.qpproj`: the atlas's regions;
- `data/<image id>/ABBA-RoiSet-<atlas>.zip`: the section's regions;
- `data/<image id>/ABBA-Transform-<atlas>.json`: the map from atlas
  coordinates to the image's pixels, warp included (as a spline within
  10 µm of it; a section whose warp a spline cannot follow that closely gets
  no transform file, and the export names it in `facts["no_transform"]`).

The outlines are traced on the image LangSlice registered (its working copy:
a large scan's pyramid level 1,536 to 3,072 pixels on its longer side) and
scaled to the image's full resolution.

## Put them on the images

Install the ABBA extension in QuPath 0.6 or 0.7: **Extensions ‣ Manage extensions ‣
Manage extension catalogs**, add `https://github.com/BIOP/qupath-biop-catalog`,
and install **QuPath ABBA extension** (it brings Warpy; the catalog picks the
version for your QuPath).

Open the project and an image, then choose **Extensions ‣ ABBA ‣ Load Atlas
Annotations into Open Image**: pick **Split Left and Right Regions**, the
atlas, and `acronym` for the names. The image then holds one annotation,
`Root`, with the regions inside it the way the atlas nests them, each named
by its acronym, classed `Left: <acronym>` or `Right: <acronym>` in the
atlas's colour, and locked. Loading again replaces them.

For every image at once, open **Automate ‣ Script editor**, write the line
the menu adds to the image's workflow:

```groovy
qupath.ext.biop.abba.AtlasTools.loadWarpedAtlasAnnotations(getCurrentImageData(), "allen_mouse_25um@1.2", "acronym", true, true)
```

with your atlas's name, and choose **Run ‣ Run for project**. The extension's
**Extensions ‣ ABBA ‣ Scripts ‣ Compute cell centroid atlas coordinates**
reads the transform to give each detection its atlas coordinates.

## Count cells with BraiAn

[BraiAn](https://silvalab.codeberg.page/BraiAn/)'s QuPath extension
(BraiAnDetect, catalog
`https://github.com/carlocastoldi/qupath-extension-braian-catalog`) detects
cells and counts them per region of the annotations loaded above. Its script
`compute_classify_overlap_export_exclude_detections.groovy` names ABBA's
built-in atlas, `atlasName = "allen_mouse_10um_java"`: set it to your atlas's
name (`"allen_mouse_25um@1.2"`), or to `null` to take any `Root`. BraiAn needs
the image's pixel size in µm: set it on QuPath's **Image** tab when the file
does not record it.
