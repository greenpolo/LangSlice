# DMC-BrainMap

[DMC-BrainMap](https://github.com/hejDMC/napari-dmc-brainmap) counts cells on
a LangSlice registration.

:::{admonition} Linear only
:class: warning

Warps are left out. For warped sections, count with [PyNutil](quint.md).
:::

## Export

**Export ‣ DMC-BrainMap (folder)** writes the animal folder
`brains/<brain>/exports/dmc_brainmap/<brain>/`.

## Count cells

1. Install DMC-BrainMap 0.2.0b2:

   ```bash
   conda create -n dmc-brainmap python=3.12 -y
   conda activate dmc-brainmap
   pip install "napari-dmc-brainmap==0.2.0b2" pyqt5
   napari
   ```

2. Put one image per section in the animal folder as `rgb/<name>_rgb.tif`,
   named as in `sharpy_track/dapi/`.
3. Segment them in the **Segmentation** widget.
4. **Plugins ‣ dmc_brainmap ‣ Create results file** with registration channel
   **dapi** and segmentation type **cells**.

Each cell's region is written to `results/cells/<channel>/<brain>_cells.csv`.
