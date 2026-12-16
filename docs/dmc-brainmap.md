# DMC-BrainMap

[DMC-BrainMap](https://github.com/hejDMC/napari-dmc-brainmap)
([docs](https://napari-dmc-brainmap.readthedocs.io/en/latest/),
[paper](https://doi.org/10.1016/j.crmeth.2026.101302)) is a napari plugin
that maps cells to an atlas. LangSlice exports an animal folder it reads, so
it counts cells on LangSlice's registration.

:::{admonition} Linear only
:class: warning

DMC-BrainMap holds no warps, so cells are placed where the section sat before
warping. For warped sections, count with [PyNutil](quint.md) instead.
:::

## Export

Choose **Export ‣ DMC-BrainMap (folder)**, or in Python:

```python
import langslice

job = langslice.open_job("/data/exp12/brains/M04")
job.export("dmc_brainmap")
```

This writes `exports/dmc_brainmap/M04/`; the brain's name is the animal id.

| File | What it is |
|---|---|
| `params.json` | The atlas and cutting plane |
| `sharpy_track/dapi/` | Each section resized to the atlas plane (`<name>_downsampled.tif`), and `registration.json` |
| `langslice_export.json` | Sections left unregistered (`not_registered`) or without their warp (`warps_left_out`) |

The registration goes in the `dapi` channel folder. Pass `channel="green"`
(or `n3`, `cy3`, `cy5`) for another, and `section_image=` for a section
image other than `preprocessed`. Export again after any correction.

## Count cells in DMC-BrainMap

1. **Install** DMC-BrainMap 0.2.0b2 in its own environment:

   ```bash
   conda create -n dmc-brainmap python=3.12 -y
   conda activate dmc-brainmap
   pip install "napari-dmc-brainmap==0.2.0b2" pyqt5
   napari
   ```

2. **Check** the registration: **Plugins ‣ dmc_brainmap ‣ Registration**,
   input path the animal folder, registration channel **dapi**, **Start
   Registration GUI**. Answer **Yes** to loading the registration; **No**
   overwrites it.
3. **Add your images** as `rgb/<name>_rgb.tif`, with `<name>` as in
   `sharpy_track/dapi/<name>_downsampled.tif`, at any size with the
   registered images' proportions.
4. **Segment** them in the **Segmentation** widget, or write
   `segmentation/cells/<channel>/<name>_cells.csv` with `Position X` and
   `Position Y` in `rgb` pixels.
5. **Count:** **Plugins ‣ dmc_brainmap ‣ Create results file**, input path
   the animal folder, segmentation folder **rgb**, registration channel
   **dapi**, segmentation type **cells**. Results go to
   `results/cells/<channel>/M04_cells.csv`.

## Limits

- Coronal and sagittal sections. Sagittal needs 0.2.0b2; 0.1.8 fails on it.
- Positions are stored in whole atlas voxels, so a cell can move up to one
  voxel. Its region changes only at a border.
- The registration window shows sections stretched to the atlas plane, and
  sagittal planes with anterior at the top.
- Bregma is known only for `allen_mouse_10um`, `whs_sd_rat_39um` and
  `azba_zfish_4um`. On other atlases it is estimated, which shifts the
  millimetre coordinates but not the regions.
