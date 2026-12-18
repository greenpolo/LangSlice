# QuPath

LangSlice writes its atlas regions into a [QuPath](https://qupath.github.io)
project the way [ABBA](abba.md) does, so QuPath's ABBA extension loads them
and [BraiAn](https://silvalab.codeberg.page/BraiAn/) counts cells in them.
Their own guides apply from there; this page gives what differs for a
LangSlice export.

## Bring a QuPath project in

**Add images** and choose its `project.qpproj`. Each image becomes a section,
at the pixel size set in QuPath. Images that are not files on this computer
(OMERO), were rotated or cropped in QuPath, or are missing are left out, with
the reason.

## Export

**Export ‣ QuPath project (.qpproj)** on **Review & export**. A section from a
QuPath project goes back into that project; any other goes into
`brains/<brain>/exports/qupath/project.qpproj`. The files are the ones ABBA's
**Export Registrations To QuPath Project** writes, named after the atlas and
its version, such as `allen_mouse_25um@3.1`: the export's message and the
`-Ontology.json` file beside the `.qpproj` give the name. A section whose warp
a thin-plate spline cannot follow within 10 µm gets no `ABBA-Transform` file,
so QuPath has no atlas coordinates for its cells.

## Load the regions with the ABBA extension

Install QuPath and its ABBA extension as
[ABBA's installation page](https://abba-documentation.readthedocs.io/en/latest/installation/installation.html#install-qupath)
says (QuPath 0.6 works too), then follow
[Analyse in QuPath](https://abba-documentation.readthedocs.io/en/latest/guide/qupath_analysis.html).
In **Extensions ‣ ABBA ‣ Load Atlas Annotations into Open Image**, choose
**Split Left and Right Regions**, your atlas and `acronym`, as BraiAn needs.
For every image at once, run this in **Automate ‣ Script editor** with
**Run ‣ Run for project**:

```groovy
qupath.ext.biop.abba.AtlasTools.loadWarpedAtlasAnnotations(getCurrentImageData(), "allen_mouse_25um@3.1", "acronym", true, true)
```

## Count cells with BraiAn

Install BraiAn's extension from the catalog
`https://github.com/carlocastoldi/qupath-extension-braian-catalog` and follow
[BraiAn for QuPath](https://silvalab.codeberg.page/BraiAn/braian-qupath/).
For a LangSlice export:

- In BraiAn's script, set `atlasName` to your atlas's name
  (`"allen_mouse_25um@3.1"`) instead of `"allen_mouse_10um_java"`. Left as it
  is, the script detects cells but saves no counts.
- BraiAn needs the pixel size in µm: set it on QuPath's **Image** tab if it
  shows pixels.
- LangSlice's own project is the folder `brains/<brain>/exports/qupath/`:
  `BraiAn.yml` goes there, and the counts come out in its `results/`.

## Read the counts with braian

Follow BraiAn's [Data preparation](https://silvalab.codeberg.page/BraiAn/read_qupath_data/).
In its configuration, list your brains by name under `groups`; under
`qupath: files: dirs:` set `output` to the LangSlice project's `brains`
folder, `results_subdir` to `exports/qupath/results` and `exclusions_subdir`
to `exports/qupath/regions_to_exclude`; and set `suffix: results:` to
`_regions.tsv`.
braian 1.0.5 expects ABBA's `allen_mouse_10um_java` atlas, so give its
ontology your atlas's name before reading:

```python
config.read_atlas_ontology().name = "allen_mouse_25um@3.1"
experiment = config.experiment_from_qupath(sliced=True)
```
