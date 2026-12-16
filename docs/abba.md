# ABBA

1. On **Run**, choose **Export ‣ ABBA project (.abba)**, or in Python
   `job.export("abba")`.
2. In ABBA (Allen Brain Adult Mouse Brain CCF 2017, coronal), choose
   **File ‣ Load State** and pick `brains/<brain>/exports/<brain>.abba`.

Each section opens from its own image file with its alignment and warp;
**Edit last registration** edits a warp. The project uses ABBA's own
registration types, so it reopens without LangSlice. **ABBA project, linear
only** leaves out the warps, for placing your own control points.

Works with ABBA 0.25 and 0.24.1, the Allen Mouse V3 or V3p1 atlas, and
coronal sections.

## Limits

- One cutting angle for the whole stack, as in ABBA.
- Sections left out are listed, with the reason, in `exports/abba_export.json`.
