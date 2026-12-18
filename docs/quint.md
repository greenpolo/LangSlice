# QUINT

Each brain's `exports/` holds `visualign.json` (placement and warp),
`quicknii.json` (placement only) and a numbered PNG copy of each section, for
the [QUINT workflow](https://quint-workflow.readthedocs.io). Keep them
together.

## Count cells with PyNutil

1. Segment each section into an image named after its copy, such as
   `M04_s007_seg.png` for `M04_s007.png`.
2. `pip install PyNutil`, then:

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

Use `allen_mouse_25um` for any Allen mouse job, and leave `pixel_id` on
`"auto"`.

## Adjust the warps

Open `visualign.json` in
[VisuAlign](https://quint-workflow.readthedocs.io/en/latest/VisuAlign.html)
or [VERSO](verso.md), save to a new file, and give that to PyNutil.
