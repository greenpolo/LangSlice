# Tutorial

Pictured sections: Allen Mouse Brain Connectivity Atlas, Allen Institute for
Brain Science ([connectivity.brain-map.org](https://connectivity.brain-map.org)).

## Prepare the images

- One TIFF, PNG or JPEG per section, or slides (`.czi`, `.nd2`, `.lif`,
  `.vsi`, `.svs`, `.ndpi`, OME-Zarr, OME-TIFF), or a [QuPath](qupath.md)
  project. LangSlice converts each section of a slide into its own OME-TIFF
  in the project folder. The first `.vsi` downloads about 100 MB once.
- Export other formats, such as Leica `.scn`, to OME-TIFF first.
- Include an anatomy channel (DAPI, Nissl, NeuN).
- Cell tables (CSV, TSV, Parquet, Xenium, MERSCOPE) or label masks are
  optional; every cell then gets an atlas position.

## Set up a project

Run `langslice gui` and choose **New project**. In your experiment or image
folder, create a new folder (e.g. `my_experiment/langslice-registrations`) and
choose it.

```{image} img/window/projects.webp
:alt: The Projects page, with New project at the top right and one project, Exp12 cFos, listed with its 4 brains, 48 images, atlas and the state Setting up.
:class: ls-shot
```

**1. Brains and images.** **Add images** or **Add a folder**, chosen in your
system's own dialog, then **Make brains…** to group them by folder or file
name. Or choose **New brain** and drag images into it.

```{image} img/window/make-brains.webp
:alt: The Make brains sheet set to Group by filename, listing four new brains, M12_cFos, M14_cFos, M17_cFos and M20_cFos, with their image counts.
:class: ls-shot
```

Drag images to reorder them or move them between brains. Right-click an image
or a brain to move, rename or remove it. Under a brain, note anything its
agent should know, such as torn sections.

```{image} img/window/move-images.webp
:alt: Brain M12_cFos open with sections 12 to 14 selected and being dragged onto the row of brain M17_cFos; a New brain drop zone shows below the brains.
:class: ls-shot
```

**2. Registration.** Atlas, plane, spacing, which steps to run, and
instructions for every agent.

```{image} img/window/registration.webp
:alt: The Registration step, with the atlas, cutting plane, section thickness, interval and pixel size, the three registration steps all ticked, and the instructions for all agents.
:class: ls-shot
```

**3. Agents.** Give each brain to an agent. Agents run in parallel.

```{image} img/window/agents.webp
:alt: The Agents step, with all brains assigned: Agent 1 and Agent 2 as cards at the top, each showing 2 brains and 48 sections with Model and Effort set to Session default, and an empty Unassigned area below.
:class: ls-shot
```

**4. Review run.** **Copy prompt** and send it in a new conversation with
your agent.

```{image} img/window/review-run.webp
:alt: The Review run step, with the atlas, steps and each agent's brains listed, and the project prompt with a Copy prompt button.
:class: ls-shot
```

Or skip the window and tell your agent:

```text
Register the brains in /data/exp12. Coronal sections, Allen mouse atlas, 40 µm thick, every sixth kept.
```

## Watch and check

**Run** shows what each agent is doing.

```{image} img/window/run.webp
:alt: The Run page, with the four brains across the top, Agent 1 warping five sections of M14_cFos with FireANTs on the left above its activity log, and the sections it is working on with their atlas outlines in the middle.
:class: ls-shot
```

The agent can be wrong. Check that borders follow internal anatomy, not just
the outline. **Review & export** shows each section with its atlas borders,
zoomable down to the image file's own pixels; hover to name a region. Shift+drag
a box over what is wrong, type a comment and press `Enter`, then **Copy review
prompt** and send it to the agent.

```{image} img/window/review.webp
:alt: Review of section M14_cFos_s043, with a box drawn on the upper left cortex and the comment "The cortex outline sits outside the tissue here." being typed.
:class: ls-shot
```

## Get the results

The **Export** panel of **Review & export** writes the brain for
[ABBA](abba.md), [QUINT](quint.md), [QuPath](qupath.md) or
[DMC-BrainMap](dmc-brainmap.md) into `brains/<brain>/exports/`.

```{image} img/window/export.webp
:alt: The Export menu open, listing ABBA project, ABBA project linear only, QuickNII, VisuAlign and DMC-BrainMap, each with a line on what it holds.
:class: ls-shot
```

Ask your agent for region maps ("write the region maps for M14_cFos"). Each
section gets `labels.tif` (region per pixel), `coords.tif` (atlas coordinates
per pixel) and, with cell tables, `cells_ccf.csv` (each cell's region).

To start from a QuickNII, VisuAlign, DeepSlice or ABBA registration, give
your agent the file.
