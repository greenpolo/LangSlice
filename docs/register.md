# Register brains

You set up an experiment in the LangSlice window: which images belong to which
brain, what you know about them, and which agent registers which brains. Then
you send one line to your AI app, and its agents place each section in the
atlas with LangSlice's [tools](tools.md), on your computer. The window shows
what they do, and it is where you check the result and mark what is wrong.

The sections in these pictures are from the Allen Mouse Brain Connectivity
Atlas, Allen Institute for Brain Science
([connectivity.brain-map.org](https://connectivity.brain-map.org)).

## Prepare the images

- One image file per section: TIFF (including OME-TIFF and whole-slide
  pyramids), PNG or JPEG. Leave overviews and slide labels out of the folders
  you add, or remove them in the window.
- Or slide files that hold several sections: Zeiss `.czi`, Nikon `.nd2`,
  Leica `.lif`, Olympus `.vsi`, Aperio `.svs`, Hamamatsu `.ndpi`, OME-Zarr,
  and OME-TIFF with several images. When you add them, LangSlice
  converts each section (scene) into its own OME-TIFF at full resolution, with
  the slide's pixel size and channel names, into the project's `converted/`
  folder; the slide's label, overview and macro images are left out. A large
  scan takes about half a minute per section, and the converted files can be
  bigger than the slide (a compressed 16-bit `.vsi` grows about five times).
  The first `.vsi` needs the internet once: LangSlice fetches Java and
  Bio-Formats to read it (about 100 MB).
- Or a [QuPath](qupath.md) project: its images at the pixel sizes set in
  QuPath.
- Export other formats (Leica `.scn`, for one) to OME-TIFF first, for
  example in Fiji with **File ‣ Save As ‣ OME-TIFF…**.
- Keep a channel that shows the anatomy (DAPI, Nissl, NeuN). A tracer channel
  alone shows too little of it.
- A TIFF saved by Fiji or a microscope records its pixel size, as does every
  slide format, and LangSlice reads it. PNG and JPEG never do: give the pixel
  size in the window.
- If you segmented cells, keep each channel's cell table or label mask (one
  per section, or one table for the brain). CSV, TSV and Parquet tables with
  x/y centroids work, including Xenium and MERSCOPE tables as they are. The
  agent can fit on them, and LangSlice places every cell in the atlas.

LangSlice never changes or moves your images. A project lists them where they
are, and a slide's sections where it converted them.

## Open the window

In a terminal, run:

```bash
langslice gui
```

Once your AI app has set LangSlice up, this works in any new terminal (on
Windows, Command Prompt or PowerShell). The window opens on **Projects**.

```{image} img/window/projects.webp
:alt: The Projects page, with New project and Open folder at the top right and one project, Exp12 cFos, listed with its 4 brains, 48 images, atlas and the state Running.
:class: ls-shot
```

**New project** asks for a name and a place for it. A project is a folder of
its own: it holds `langslice-project.json`, each brain's registration under
`brains/`, and each agent's files under `agents/`. **Open folder** opens a
project made earlier. The project's setup is the four steps in its sidebar.

## 1. Brains and images

Choose **Add images**, then tick whole folders or single files. To go to a
folder, paste its path and press Enter.

```{image} img/window/add-images.webp
:alt: The Add images sheet on the folder Microscope/Exp12, with the folders M17, M20, slide01 and slide02 ticked and the Add button at the bottom right.
:class: ls-shot
```

**Add** puts the images in **Unsorted**, in no brain yet. Slides and QuPath
projects are converted first, in the background: a line under **Add images**
says which section is being converted, and names any file left out and why.

```{image} img/window/unsorted.webp
:alt: Brains and images with 48 sections in the Unsorted tray and the Make brains button at its top right.
:class: ls-shot
```

**Make brains…** sorts every unsorted image at once and shows what it will
make before you save: **One brain per folder**, **Group by filename** (names
like `M12_cFos_s022` and `M14_cFos_s022` go into brains `M12_cFos` and
`M14_cFos`), or **Add to one brain**.

```{image} img/window/make-brains.webp
:alt: The Make brains sheet set to Group by filename, listing four new brains, M12_cFos, M14_cFos, M17_cFos and M20_cFos, with their image counts.
:class: ls-shot
```

Each brain is one row. Click a row to open it: its sections fill the row in
order, numbered. Then put right whatever the grouping got wrong:

- Click an image to select it, Shift-click for a range, Ctrl-click (Cmd on
  macOS) to add one, or drag a box from an empty place. Double-click an image,
  or press Space, to see it larger.
- Drag the selection to put it in order, onto another brain's row (hold it
  there to open that brain and drop it in place), onto **Unsorted**, or onto
  **New brain**, which appears below the brains while you drag.
- Drag a brain's row onto another brain to merge the two.
- While images are selected, the bar at the bottom offers **Move to**, **New
  brain** and **Remove**. Remove takes the images out of the project; the
  files stay where they are.
- A brain's **⋯** menu holds **Rename**, **Brain settings**, **Sort by file
  name**, **Reverse order** and **Move images to Unsorted**.

```{image} img/window/move-images.webp
:alt: Brain M12_cFos open with sections 12 to 14 selected and being dragged onto the row of brain M17_cFos; a New brain drop zone shows below the brains.
:class: ls-shot
```

Images left in **Unsorted** are not registered.

Under an open brain's sections, write anything the agent should know about
that brain: its stain, torn or missing sections, sections out of order, which
hemisphere is marked, what its cell maps show. The agent gets it as you wrote
it.

**Brain settings** is for a brain that differs from the rest. A field left
empty shows in grey the value that applies: the project's, or for the pixel
size the one the brain's files record. **Add cell maps…** adds the brain's
cell tables or label masks: a folder of files named like their sections, or
one table.

```{image} img/window/brain-settings.webp
:alt: Brain settings of M14_cFos, with the atlas, plane, thickness and interval in grey from the project, a pixel size of 11.2 µm in grey from the files, one cell map table, and the brain's note.
:class: ls-shot
```

## 2. Registration

```{image} img/window/registration.webp
:alt: The Registration step, with the atlas, cutting plane, section thickness, interval and pixel size, the three registration steps all ticked, and the instructions for all agents.
:class: ls-shot
```

- **Atlas** and **Cutting plane** of the brains.
- **Section thickness** and **Interval between sections**: the distance from
  one kept section to the next, such as 240 µm for every sixth 40 µm section.
- **Pixel size**, when the files do not record it.
- **Registration steps**: **Positioning** places each section at its atlas
  depth and cutting angles, **In-plane alignment** rotates, shifts and
  scales it onto its atlas plane, and **Deformable registration** bends the
  atlas onto the tissue. Untick a step you do not want.
- **Instructions for all agents**: what holds for the whole experiment, in
  your own words, such as the regions you care about or "Never mirror a
  section". The agents get it as you wrote it.
- **Registration engines** lists the methods the agents may use. Unticking
  one adds "Do not use … in this project." to the instructions.

## 3. Agents

Each agent is one AI session that registers the brains you give it. Agents
work side by side, so big or difficult brains are better spread over several.

```{image} img/window/agents.webp
:alt: The Agents step, with all brains assigned: Agent 1 has M12_cFos and M14_cFos, Agent 2 has M17_cFos and M20_cFos, each with Model and Effort set to Session default.
:class: ls-shot
```

Drag a brain from **Unassigned** onto an agent, or select several and choose
**Assign**. **Add agent** makes another. A brain left in **Unassigned** is not
registered. In Claude Code, **Model** and **Effort** choose a model and effort
for that agent; **Session default** uses your conversation's own.

## 4. Review run

```{image} img/window/review-run.webp
:alt: The Review run step, with the atlas, steps and each agent's brains listed, and the project prompt with a Copy prompt button.
:class: ls-shot
```

Check the summary, then **Copy prompt**. Open a new conversation in Claude
Code (the **Code** tab of the Claude desktop app), Codex or Antigravity, paste
the line and send it. Your agent reads the project, asks in one message for
anything it still needs, and starts the agents. The window starts nothing
itself, and closing it does not stop the run.

The agent can also set the project up without the window. Tell it where the
images are and what you know:

```text
Register the brains in /data/exp12. Coronal sections, Allen mouse atlas. The sections are 40 µm thick and every sixth one was kept. M14_s085.tif has a torn left cortex. Never mirror a section.
```

It asks where to make the project, groups the images into brains, and asks
you to check the brains in the window before anything runs. On Windows, name
folders as Windows writes them, such as `C:\Users\you\Documents\exp12`.

## Watch the run

**Run** shows every brain of the project: its agent, what it is doing, and how
many sections are placed, aligned, warped and checked. **Follow active agent**
switches to the brain an agent is working on; click a brain to stay on it.

```{image} img/window/run.webp
:alt: The Run page, with the four brains across the top, Agent 1 warping five sections of M14_cFos with FireANTs on the left above its activity log, and the sections it is working on with their atlas outlines in the middle.
:class: ls-shot
```

On the left are the agent's current step and its activity log: its messages,
the scripts it runs and the pictures it looks at. The middle shows the
sections the agent is working on, with the atlas borders drawn on them, and
the stack along the cutting axis below. **3D** shows them in the atlas.

## Check the result

The agent can be wrong without noticing. Look at every section's overlay. The
borders should follow internal anatomy such as the ventricles, the corpus
callosum and the hippocampus, not only the outline. Along the cutting axis,
the sections should sit in cutting order, each at the atlas level with the
same structures.

Choose **Review** (or press `r`) to go through the sections one at a time, with
the arrow keys. Drag a box around what is wrong, type what should change and
press Enter.

```{image} img/window/review.webp
:alt: Review of section M14_cFos_s043, with a box drawn on the upper left cortex and the comment "The cortex outline sits outside the tissue here." being typed.
:class: ls-shot
```

When you are done, choose **Copy review prompt** and send the line in your
agent's conversation. The agent looks at each comment and runs that brain
again. A comment whose section changed since is marked *revised*.

You can also tell your agent what is wrong, by filename: "M14_cFos_s043.tif is
placed too far anterior." Earlier registrations of each section are kept, so
any section can go back ("put M14_cFos_s043.tif back to registration 2", or
"undo the last change to M14_cFos_s043.tif").

## Get the results

Each brain's results are in the project, in `brains/<brain>/`, once its agent
has submitted it:

| File | What it is |
|---|---|
| `registration.json` | Each section's placement in the atlas |
| `exports/quicknii.json`, `exports/visualign.json` | For the [QUINT](quint.md) tools (PyNutil, VisuAlign), with a PNG copy of each section beside them. `visualign.json` carries the warps. |

**Export** in the top bar of **Run** writes the brain on screen for another
program, into its `exports/` folder: an [ABBA](abba.md) project (with or
without the warps), QuickNII and VisuAlign files, the atlas regions for
[QuPath](qupath.md), or a [DMC-BrainMap](dmc-brainmap.md) folder.

```{image} img/window/export.webp
:alt: The Export menu open, listing ABBA project, ABBA project linear only, QuickNII, VisuAlign and DMC-BrainMap, each with a line on what it holds.
:class: ls-shot
```

Region maps are written when you ask your agent ("write the region maps for
M14_cFos"), into `sections/<name>/` of the brain's folder:

- `labels.tif`: each pixel's atlas region id.
- `labels_fiji.tif` and `labels.csv`: the same regions, ready to view in Fiji.
- `coords.tif`: each pixel's atlas coordinates.
- `residual.tif` (with a warp): each pixel's warp displacement.
- `maps.json`: what the maps were made from.
- `cells_ccf.csv` (with cell maps): every cell with its atlas coordinates and
  region. Cells from a channel a fit read are marked `fitted_on`; their
  regions are not an independent count.

Without cell maps, count cells with [PyNutil](quint.md), or read `labels.tif`
at each cell's pixel. The maps are at LangSlice's working size, at most 3072
pixels across, unless you ask for full resolution. Ask for them again after a
correction, and export again.

## Start from an existing registration

If you already placed a brain's sections in QuickNII, VisuAlign, DeepSlice or
[ABBA](abba.md), give your agent the file: "Start M14_cFos from my QuickNII
file /data/exp12/M14/series.json and add a warp to each section." LangSlice
keeps your placement and fits a warp to each section. Say so if the agent may
also correct the placement.
