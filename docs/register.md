# Tutorial

:::{container} ls-credit
Pictured sections: Allen Mouse Brain Connectivity Atlas, Allen Institute for
Brain Science ([connectivity.brain-map.org](https://connectivity.brain-map.org)).
:::

## Before you start

You talk to one agent, the **main agent**, in Claude Code, Antigravity or
Codex. It sets the project up with you, starts the registration, checks the
results and exports them. The registration itself is done by **LangSlice
agents**, which are [subagents](https://code.claude.com/docs/en/sub-agents)
that the main agent spawns. This gives each LangSlice agent a sandbox, a clean
workspace where it focuses only on registration.

<figure class="ls-diagram">
<svg class="ls-diagram-wide" viewBox="0 0 640 220" role="img" aria-label="You talk to the main agent, which launches two LangSlice agents.">
<g fill="none" stroke="currentColor" stroke-width="1.5">
<rect class="ls-diagram-main" x="92" y="70" width="240" height="80" rx="10"/>
<rect x="410" y="20" width="210" height="70" rx="10" opacity="0.6"/>
<rect x="410" y="130" width="210" height="70" rx="10" opacity="0.6"/>
<path d="M58 110 H86 M80 104 L86 110 L80 116"/>
<path d="M332 110 C370 110 368 55 404 55 M397 50 L404 55 L397 61"/>
<path d="M332 110 C370 110 368 165 404 165 M397 159 L404 165 L397 170"/>
</g>
<g fill="currentColor" font-family="inherit">
<text x="12" y="115" font-size="15">You</text>
<text x="212" y="104" font-size="16" font-weight="600" text-anchor="middle">Main agent</text>
<text x="212" y="126" font-size="13" text-anchor="middle" opacity="0.75">sets up, launches, exports</text>
<text x="515" y="50" font-size="15" font-weight="600" text-anchor="middle">LangSlice agent 1</text>
<text x="515" y="71" font-size="13" text-anchor="middle" opacity="0.75">registers its brains</text>
<text x="515" y="160" font-size="15" font-weight="600" text-anchor="middle">LangSlice agent 2</text>
<text x="515" y="181" font-size="13" text-anchor="middle" opacity="0.75">registers its brains</text>
</g>
</svg>
<svg class="ls-diagram-tall" viewBox="0 0 340 276" role="img" aria-label="You talk to the main agent, which launches two LangSlice agents.">
<g fill="none" stroke="currentColor" stroke-width="1.5">
<rect class="ls-diagram-main" x="50" y="56" width="240" height="80" rx="10"/>
<rect x="5" y="198" width="160" height="72" rx="10" opacity="0.6"/>
<rect x="175" y="198" width="160" height="72" rx="10" opacity="0.6"/>
<path d="M170 28 V50 M164 44 L170 50 L176 44"/>
<path d="M170 136 C170 168 85 160 85 192 M80 185 L85 192 L90 185"/>
<path d="M170 136 C170 168 255 160 255 192 M250 185 L255 192 L260 185"/>
</g>
<g fill="currentColor" font-family="inherit">
<text x="170" y="20" font-size="15" text-anchor="middle">You</text>
<text x="170" y="90" font-size="16" font-weight="600" text-anchor="middle">Main agent</text>
<text x="170" y="112" font-size="13" text-anchor="middle" opacity="0.75">sets up, launches, exports</text>
<text x="85" y="229" font-size="14" font-weight="600" text-anchor="middle">LangSlice agent 1</text>
<text x="85" y="251" font-size="13" text-anchor="middle" opacity="0.75">registers its brains</text>
<text x="255" y="229" font-size="14" font-weight="600" text-anchor="middle">LangSlice agent 2</text>
<text x="255" y="251" font-size="13" text-anchor="middle" opacity="0.75">registers its brains</text>
</g>
</svg>
</figure>

## Prepare the images

- One TIFF, PNG or JPEG per section, or slides (`.czi`, `.nd2`, `.lif`,
  `.vsi`, `.svs`, `.ndpi`, OME-Zarr, OME-TIFF), or a [QuPath](qupath.md)
  project. Your image files are never changed: LangSlice reads single images
  where they are, and writes each section of a slide to a new OME-TIFF in the
  project's `converted/` folder. The first `.vsi` downloads about 100 MB once.
- Export other formats, such as Leica `.scn`, to OME-TIFF first.
- Set the pixel size (µm per pixel) if the files don't record it; PNG and
  JPEG never do.
- (Optional) Name channels based on anatomy (DAPI, Nissl, NeuN).
- (Optional) Cell tables or segmentations (CSV, TSV, Parquet, Xenium,
  MERSCOPE) for spatial transcriptomics or other methods.

## Set up a project

### Option 1: Ask your agent (recommended)

Tell your agent where the images are and what it needs to know, for example:

```text
Set up a LangSlice project for my experiment. The images are in
~/exp12/images, one folder per mouse. Put the project in
~/exp12/langslice-registrations. Coronal sections of adult C57BL/6
mice, Allen mouse atlas. Sections are 40 µm thick and every sixth
one was imaged. Only the left hemisphere was scored.
```

Tell it:

- where the images are, and where the project goes;
- the species and atlas, and the cutting plane;
- the section thickness, and the interval between imaged sections;
- which hemisphere is marked or was scored;
- the pixel size, if the files don't record it (PNG and JPEG never do).

It makes the project and asks for anything missing. Check the brains in the
window (`langslice gui`), then ask it to register them.

### Option 2: Set it up in the window

Run `langslice gui` and choose **New project**. In your experiment or image
folder, create a new folder (e.g. `my_experiment/langslice-registrations`) and
choose it.

**1. Brains and images.** **Add images** or **Add a folder**, chosen in your
system's own dialog, then **Make brains…** to group them by folder or file
name. Or choose **New brain** and drag images into it.

```{image} img/window/make-brains.webp
:alt: The Make brains sheet set to Group by filename, listing four new brains, M12_cFos, M14_cFos, M17_cFos and M20_cFos, with their image counts.
:class: ls-shot
:width: 360px
```

Drag images to reorder them or move them between brains. Right-click an image
or a brain to move, rename or remove it. Under a brain, note anything its
agent should know, such as torn sections.

```{image} img/window/move-images.webp
:alt: Brain M12_cFos open with sections 12 to 14 selected and being dragged onto the row of brain M17_cFos; a New brain drop zone shows below the brains.
:class: ls-shot
:width: 100%
```

**2. Registration.** Atlas, plane, spacing, which steps to run, and
instructions for every agent.

```{image} img/window/registration.webp
:alt: The Registration step, with the atlas, cutting plane, section thickness, interval and pixel size, the three registration steps all ticked, and the instructions for all agents.
:class: ls-shot
:width: 100%
```

**3. Agents.** Give each brain to an agent. Agents run in parallel.

```{image} img/window/agents.webp
:alt: The Agents step, with all brains assigned: Agent 1 and Agent 2 as cards at the top, with 2 brains and 28 sections and 2 brains and 20 sections, Model and Effort set to Session default, and an empty Unassigned area below.
:class: ls-shot
:width: 100%
```

**4. Review run.** **Copy prompt** and send it in a new conversation with
your agent.

```{image} img/window/review-run.webp
:alt: The Review run step, with the atlas, steps and each agent's brains listed, and the project prompt with a Copy prompt button.
:class: ls-shot
:width: 100%
```

## Watch and check

**Run** shows what each agent is doing.

```{image} img/window/run-finished.webp
:alt: The Run page of a finished project with two agents: agent-a and agent-b to choose from at the top left, the sections agent-a worked on last with their atlas borders, its latest words in a bubble with Submitted under it, the pictures it looked at in a tray at the bottom right, and the Placed, Aligned and Warped bars of its brains Mouse-01 and Mouse-02 along the foot.
:class: ls-shot
:width: 100%
```

The agent can be wrong. Check that borders follow internal anatomy, not just
the outline. **Review & export** shows each section with its atlas borders,
zoomable down to the image file's own pixels; hover to name a region. Shift+drag
a box over what is wrong, type a comment and press `Enter`, then **Copy review
prompt** and send it to the agent.

```{image} img/window/review.webp
:alt: Review & export on brain Mouse-01, section s068_102127659 (13 of 24) with its atlas borders, a box drawn on the upper left cortex and the comment "The cortex outline sits outside the tissue here." being typed, the brain's sections listed on the left and the Export panel on the right.
:class: ls-shot
:width: 100%
```

## Get the results

The **Export** panel of **Review & export** writes the brain for the program
you take it to, into `brains/<brain>/exports/`:

```{image} img/window/export.webp
:alt: The Export panel, with ABBA project, QuickNII and VisuAlign under Adjust the registration by hand, and QuPath project, Fiji ROI sets, napari OME-Zarr, PyNutil, DMC-BrainMap and Region maps under Analyse, each with a line on what it opens in.
:class: ls-shot ls-aside
:width: 220px
```

- **Adjust the registration by hand** in [ABBA](abba.md), QuickNII or
  VisuAlign ([QUINT](quint.md)), or [VERSO](verso.md) from the VisuAlign file.
- **Analyse** in [QuPath](qupath.md), [Fiji](fiji.md), [napari](napari.md),
  [PyNutil](quint.md#count-cells-with-pynutil) (the VisuAlign file) or
  [DMC-BrainMap](dmc-brainmap.md). **Region maps** give each section's
  `labels.tif` (region per pixel), `coords.tif` (atlas coordinates per
  pixel) and, with cell tables, `cells_ccf.csv` (each cell's region), in
  `brains/<brain>/sections/<section>/`, for Python or any other program.

Your agent can write any of them too ("export M14_cFos for Fiji").

To start from a QuickNII, VisuAlign, DeepSlice or ABBA registration, give
your agent the file.
