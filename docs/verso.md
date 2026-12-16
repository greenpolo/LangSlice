# VERSO

:::{admonition} VERSO is in early development
:class: warning

VERSO has no release yet. Its features and file formats may change.
:::

[VERSO](https://github.com/LeonardoLupori/verso) is a desktop app for
registering sections to the Allen mouse atlas by hand. It opens LangSlice's
`visualign.json`, so you can adjust a registration there and then count cells
with PyNutil. It handles Allen mouse jobs, coronal or sagittal, but not
Waxholm rat.

## Install

From source with [uv](https://docs.astral.sh/uv/), which also fetches the
Python 3.12 VERSO needs:

```bash
git clone https://github.com/LeonardoLupori/verso.git
cd verso
uv sync
uv run verso
```

VERSO downloads the Allen mouse atlas when you open your first project.

## Open a LangSlice registration

1. **File ‣ Import ‣ QuickNII / VisuAlign project…**
2. Give a **Name** and a **Location** for VERSO's project folder.
3. Under **Alignment file**, **Browse…** to
   `brains/<brain>/exports/visualign.json`. VERSO fills in the atlas, the
   cutting plane and the **Registration images**.
4. Choose the images:
   - To refine and count with PyNutil, leave **Use these images as the
     full-resolution originals** ticked.
   - For VERSO's own full-resolution exports, untick it and **Add images…**
     your original files. VERSO matches them to sections by file name.

   The registration is the same either way.
5. **OK**. The **Warp** view shows LangSlice's warp.

## Refine, then count with PyNutil

1. Adjust sections in **Align** and **Warp**, then **File ‣ Save all**
   (Ctrl+S).
2. **Export ‣ For QUINT ‣ VisuAlign JSON…**. The PNG copies VERSO offers are
   for QuickNII and VisuAlign; PyNutil does not need them.
3. Count as in [QUINT](quint.md), with this file in place of LangSlice's. Section
   numbers are kept, so segmentations named with `_sNNN` still match.

## Limits

- LangSlice's warp arrives as about 1,000 control points per section, which
  the **Warp** view moves one at a time.
- Count with PyNutil, not **Export ‣ Quantify**. VERSO reads regions from the
  opposite hemisphere, so near borders that differ between the two halves
  (about 2% of tissue pixels) its regions disagree with PyNutil's.
