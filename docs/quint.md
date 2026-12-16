# QUINT

LangSlice exports in the formats of the
[QUINT workflow](https://quint-workflow.readthedocs.io): count cells per
region with [PyNutil](https://github.com/Neural-Systems-at-UIO/PyNutil), and
view or adjust the warps in VisuAlign.

## The files

Once a brain is submitted, `brains/<brain>/exports/` holds:

| File | What it is |
|---|---|
| `visualign.json` | Each section's placement and warp. Use this one. |
| `quicknii.json` | Placement only, no warps |
| `<name>_sNNN.png` | A numbered copy of each section, which both files point to |

Keep them in one folder. QuickNII and VisuAlign run on Windows and macOS and
know only the Allen mouse and Waxholm rat atlases. PyNutil runs anywhere,
with any BrainGlobe atlas.

## Count cells with PyNutil (recommended)

If you gave LangSlice cell tables, its region maps already include
`cells_ccf.csv` ([Register brains](register.md#get-the-results)). PyNutil
counts from segmentation images instead:

1. **Segment** each section with any tool (ilastik, Cellpose, a Fiji
   threshold): objects in one colour on a plain background, named after the
   section's copy with its `_sNNN` (`M04_s007_seg.png` for `M04_s007.png`),
   any size with the copy's proportions.
2. **Install** it: `pip install PyNutil`, or the Windows and macOS app from
   its [releases](https://github.com/Neural-Systems-at-UIO/PyNutil/releases).
3. **Run** it. In the app, choose the atlas, `exports/visualign.json`, your
   segmentation folder, and object colour **auto**. In Python:

   ```python
   from brainglobe_atlasapi import BrainGlobeAtlas
   import PyNutil as pnt

   atlas = BrainGlobeAtlas("allen_mouse_25um")
   alignment = pnt.read_alignment("/data/exp12/brains/M04/exports/visualign.json")
   segmentations = pnt.read_segmentation_dir("/data/exp12/segmentations/M04", pixel_id="auto")
   coords = pnt.seg_to_coords(segmentations, alignment, atlas)
   counts = pnt.quantify_coords(coords, atlas)
   pnt.save_analysis("/data/exp12/pynutil/M04", coords, atlas, label_df=counts)
   ```

You get each region's object count and area per hemisphere, and point clouds
for [MeshView](https://meshview.apps.ebrains.eu/?atlas=ABA_Mouse_CCFv3_2017_25um).

- **Atlas:** `allen_mouse_25um` for any Allen mouse job, whatever resolution
  it ran at, since the export is on that grid. Otherwise, the job's own atlas.
- **Colour:** leave it on auto, or draw objects in black. PyNutil reads a
  colour you set as blue, green, red, so red set as red finds nothing.
- If `BrainGlobeAtlas` fails with “cannot safely cast non-equivalent int64 to
  uint16”, run `pip install "pandas==3.0.5"`.

## Look at the warps in VisuAlign

Open `exports/visualign.json` in
[VisuAlign](https://quint-workflow.readthedocs.io/en/latest/VisuAlign.html).
The warp arrives as about a thousand markers per section. Save changes to a
new file with **File ‣ Save As** and give that file to PyNutil.
[VERSO](verso.md) opens the same file.
