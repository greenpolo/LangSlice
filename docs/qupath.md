# QuPath

LangSlice writes its atlas regions into a [QuPath](https://qupath.github.io)
project the way [ABBA](abba.md) does, so QuPath's ABBA extension loads them,
and from there [BraiAn](https://silvalab.codeberg.page/BraiAn/braian-qupath/)
counts cells in them.

## Bring a QuPath project in

**Add images** and choose its `project.qpproj`. Each image becomes a section,
at the pixel size set in QuPath.

## Export

**Export ‣ QuPath project (.qpproj)** on **Review & export**. A section from a
QuPath project goes back into that project; any other goes into
`brains/<brain>/exports/qupath/project.qpproj`.

## Load the regions with the ABBA extension

Install the ABBA extension as
[ABBA's installation page](https://abba-documentation.readthedocs.io/en/latest/installation/installation.html#install-qupath)
says, then follow
[Analyse in QuPath](https://abba-documentation.readthedocs.io/en/latest/guide/qupath_analysis.html):
**Extensions ‣ ABBA ‣ Load Atlas Annotations into Open Image**. The atlas is
named after its version, such as `allen_mouse_25um@3.1`; the export's message
gives the name.
