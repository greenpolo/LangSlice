# QuPath

LangSlice writes its regions into a [QuPath](https://qupath.github.io)
project the way [ABBA](abba.md) does. QuPath's ABBA extension loads them as
annotations, and [BraiAn](https://silvalab.codeberg.page/BraiAn/) counts
cells in them.

## Bring a QuPath project in

Choose **Add images** and select its `project.qpproj`. Each image becomes a
section, at the pixel size set in QuPath. The QuPath project and its images
stay as they are. Images that are not files on this computer (OMERO), were
rotated or cropped in QuPath, or are missing are left out, with the reason.

## Export

**Export ‣ QuPath project (.qpproj)** on **Review & export**. A section from a
QuPath project goes back into that project; any other goes into
`brains/<brain>/exports/qupath/project.qpproj`. The files are the ones ABBA's
**Export registrations to QuPath project** writes, named after the atlas,
such as `allen_mouse_25um@1.2` (the export names it).

## Load the regions with the ABBA extension

1. In QuPath 0.6 or 0.7, **Extensions ‣ Manage extensions ‣ Manage extension
   catalogs**, add `https://github.com/BIOP/qupath-biop-catalog` and install
   **QuPath ABBA extension**.
2. Open an image, then **Extensions ‣ ABBA ‣ Load Atlas Annotations into Open
   Image**: **Split Left and Right Regions**, your atlas, and `acronym`.
3. For every image, run this in **Automate ‣ Script editor** with **Run ‣ Run
   for project**:

   ```groovy
   qupath.ext.biop.abba.AtlasTools.loadWarpedAtlasAnnotations(getCurrentImageData(), "allen_mouse_25um@1.2", "acronym", true, true)
   ```

See ABBA's [Analyse in QuPath](https://abba-documentation.readthedocs.io/en/latest/guide/qupath_analysis.html)
for what else the extension does, such as each cell's atlas coordinates.

## Count cells with BraiAn

Follow [BraiAn for QuPath](https://silvalab.codeberg.page/BraiAn/braian-qupath/).
In its script, set `atlasName` to your atlas's name (`"allen_mouse_25um@1.2"`)
instead of `"allen_mouse_10um_java"`. BraiAn needs the pixel size in µm: set
it on QuPath's **Image** tab if the file does not record it.
