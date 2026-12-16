# Register brains

Set up the experiment in the LangSlice window, then send one line to your AI
app. Its agents register the brains with LangSlice's [tools](tools.md); the
window shows their work and is where you check it.

The sections pictured are from the Allen Mouse Brain Connectivity Atlas,
Allen Institute for Brain Science
([connectivity.brain-map.org](https://connectivity.brain-map.org)).

## Prepare the images

- One file per section: TIFF (OME-TIFF and whole-slide pyramids included),
  PNG or JPEG. Leave out overviews and slide labels.
- Convert `.czi`, `.vsi`, `.ndpi` and `.svs` to TIFF first (in Fiji,
  **File ‣ Save As ‣ Tiff…**).
- Keep an anatomy channel (DAPI, Nissl, NeuN). A tracer alone shows too little.
- PNG and JPEG carry no pixel size: enter it in the window. TIFFs from Fiji
  or a microscope do.
- Segmented cells: keep each channel's cell table or label mask, per section
  or per brain. CSV, TSV and Parquet tables with x/y centroids work, Xenium
  and MERSCOPE tables as they are. The agent can fit on them, and every cell
  gets an atlas position.

LangSlice never moves or changes your images.

## Open the window

Run `langslice gui`.

```{image} img/window/projects.webp
:alt: The Projects page, with New project and Open folder at the top right and one project, Exp12 cFos, listed with its 4 brains, 48 images, atlas and the state Running.
:class: ls-shot
```

**New project** makes a project folder: `langslice-project.json`, the brains'
registrations in `brains/`, the agents' files in `agents/`. **Open folder**
opens an existing one. Setup is the four steps in the sidebar.

## 1. Brains and images

**Add images**, then tick folders or files. Paste a path and press Enter to
go to it.

```{image} img/window/add-images.webp
:alt: The Add images sheet on the folder Microscope/Exp12, with the folders M17, M20, slide01 and slide02 ticked and the Add button at the bottom right.
:class: ls-shot
```

They land in **Unsorted**.

```{image} img/window/unsorted.webp
:alt: Brains and images with 48 sections in the Unsorted tray and the Make brains button at its top right.
:class: ls-shot
```

**Make brains…** sorts them all and previews the result: **One brain per
folder**, **Group by filename** (`M12_cFos_s022` goes to `M12_cFos`), or
**Add to one brain**.

```{image} img/window/make-brains.webp
:alt: The Make brains sheet set to Group by filename, listing four new brains, M12_cFos, M14_cFos, M17_cFos and M20_cFos, with their image counts.
:class: ls-shot
```

Click a brain's row to open it, then fix what the grouping got wrong:

- **Select:** click, Shift-click, Ctrl-click (Cmd on macOS), or drag a box.
  Space or double-click enlarges.
- **Drag** to reorder, onto another brain (hover to open it), onto
  **Unsorted**, or onto **New brain**. Drag a brain onto another to merge them.
- The bottom bar offers **Move to**, **New brain** and **Remove**, which
  drops images from the project, not from disk.
- A brain's **⋯** menu: **Rename**, **Brain settings**, **Sort by file name**,
  **Reverse order**, **Move images to Unsorted**.

```{image} img/window/move-images.webp
:alt: Brain M12_cFos open with sections 12 to 14 selected and being dragged onto the row of brain M17_cFos; a New brain drop zone shows below the brains.
:class: ls-shot
```

Images left in **Unsorted** are not registered.

Under an open brain, note what its agent should know: the stain, torn or
missing sections, sections out of order, the marked hemisphere. The agent
gets your words as written.

**Brain settings** overrides the project for one brain; grey values are
inherited. **Add cell maps…** takes a folder of files named like the
sections, or one table.

```{image} img/window/brain-settings.webp
:alt: Brain settings of M14_cFos, with the atlas, plane, thickness and interval in grey from the project, a pixel size of 11.2 µm in grey from the files, one cell map table, and the brain's note.
:class: ls-shot
```

## 2. Registration

```{image} img/window/registration.webp
:alt: The Registration step, with the atlas, cutting plane, section thickness, interval and pixel size, the three registration steps all ticked, and the instructions for all agents.
:class: ls-shot
```

- **Interval between sections:** from one kept section to the next, such as
  240 µm for every sixth 40 µm section.
- **Pixel size:** only if the files lack it.
- **Registration steps:** **Positioning** finds each section's atlas depth
  and cutting angles, **In-plane alignment** rotates, shifts and scales it,
  **Deformable registration** bends the atlas onto the tissue.
- **Instructions for all agents:** anything true of the whole experiment,
  such as the regions you care about or "Never mirror a section".
- **Registration engines:** unticking one tells the agents not to use it.

## 3. Agents

```{image} img/window/agents.webp
:alt: The Agents step, with all brains assigned: Agent 1 has M12_cFos and M14_cFos, Agent 2 has M17_cFos and M20_cFos, each with Model and Effort set to Session default.
:class: ls-shot
```

Each agent is one AI session. Agents run side by side, so spread large or
difficult brains across several. Drag brains from **Unassigned** onto an
agent, or select them and **Assign**. Unassigned brains are not registered.
In Claude Code, **Model** and **Effort** override the conversation's own.

## 4. Review run

```{image} img/window/review-run.webp
:alt: The Review run step, with the atlas, steps and each agent's brains listed, and the project prompt with a Copy prompt button.
:class: ls-shot
```

**Copy prompt**, then send it in a new Claude Code, Codex or Antigravity
conversation. The agent asks once for anything missing, then starts the
agents. Closing the window does not stop the run.

You can also skip the window and tell your agent what you have:

```text
Register the brains in /data/exp12. Coronal sections, Allen mouse atlas. The sections are 40 µm thick and every sixth one was kept. M14_s085.tif has a torn left cortex. Never mirror a section.
```

It makes the project and asks you to check the brains in the window before
anything runs. On Windows, write paths like `C:\Users\you\Documents\exp12`.

## Watch the run

```{image} img/window/run.webp
:alt: The Run page, with the four brains across the top, Agent 1 warping five sections of M14_cFos with FireANTs on the left above its activity log, and the sections it is working on with their atlas outlines in the middle.
:class: ls-shot
```

**Run** shows every brain with its agent, current step, and how many sections
are placed, aligned, warped and checked. **Follow active agent** jumps to
whichever brain is being worked on; click a brain to stay on it.

The left column is the agent's activity: its messages, scripts and the
pictures it looked at. The middle shows its sections with atlas borders, and
the stack along the cutting axis. **3D** shows them in the atlas.

## Check the result

The agent can be wrong without noticing, so check every overlay. Borders
should follow internal anatomy such as the ventricles, corpus callosum and
hippocampus, not just the outline, and the sections should sit in cutting
order.

**Review** (`r`) steps through the sections with the arrow keys. Drag a box
around what is wrong, type the fix and press Enter.

```{image} img/window/review.webp
:alt: Review of section M14_cFos_s043, with a box drawn on the upper left cortex and the comment "The cortex outline sits outside the tissue here." being typed.
:class: ls-shot
```

Then **Copy review prompt** and send it in the agent's conversation; it
reruns those brains. A comment on a section changed since is marked
*revised*.

You can also tell the agent directly: "M14_cFos_s043.tif is placed too far
anterior." Every section keeps its earlier registrations: "put
M14_cFos_s043.tif back to registration 2" or "undo the last change to
M14_cFos_s043.tif".

## Get the results

Once a brain is submitted, `brains/<brain>/` holds:

| File | What it is |
|---|---|
| `registration.json` | Each section's placement in the atlas |
| `exports/quicknii.json`, `exports/visualign.json` | For the [QUINT](quint.md) tools, with a PNG copy of each section. Only `visualign.json` has the warps. |

**Export** on **Run** writes the brain on screen into its `exports/`: an
[ABBA](abba.md) project (with or without warps), QuickNII and VisuAlign
files, or a [DMC-BrainMap](dmc-brainmap.md) folder.

```{image} img/window/export.webp
:alt: The Export menu open, listing ABBA project, ABBA project linear only, QuickNII, VisuAlign and DMC-BrainMap, each with a line on what it holds.
:class: ls-shot
```

For region maps, ask your agent ("write the region maps for M14_cFos"). Each
section gets `sections/<name>/` with:

- `labels.tif`: each pixel's atlas region id
- `labels_fiji.tif`, `labels.csv`: the same, for Fiji
- `coords.tif`: each pixel's atlas coordinates
- `residual.tif` (warped sections): each pixel's warp displacement
- `maps.json`: what the maps were made from
- `cells_ccf.csv` (with cell maps): each cell's atlas coordinates and region.
  Cells from a channel the fit used are marked `fitted_on`, since their
  counts are not independent.

Without cell maps, count with [PyNutil](quint.md) or read `labels.tif` at
each cell. Maps are at most 3072 pixels across unless you ask for full
resolution. After a correction, ask for them again and export again.

## Start from an existing registration

Give your agent the QuickNII, VisuAlign, DeepSlice or [ABBA](abba.md) file:
"Start M14_cFos from my QuickNII file /data/exp12/M14/series.json and add a
warp to each section." It keeps your placement and adds the warps. Say so if
it may also correct the placement.
