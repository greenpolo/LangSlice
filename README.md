<p align="center">
  <img alt="LangSlice. Agentic registration of brain slices. A coronal mouse section: the left half is the DAPI image with its atlas region borders in pink, the right half is drawn in text characters with region names such as CA1, TH and STR" src="https://raw.githubusercontent.com/greenpolo/LangSlice/main/assets/banner.png" width="820">
</p>

<p align="center">
  <a href="https://github.com/greenpolo/LangSlice/blob/main/LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/License-BSD%203--Clause-blue.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-blue.svg"></a>
  <a href="https://github.com/greenpolo/LangSlice/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/greenpolo/LangSlice/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://langslice.readthedocs.io"><img alt="Documentation Status" src="https://readthedocs.org/projects/langslice/badge/?version=latest"></a>
  <a href="https://doi.org/10.5281/zenodo.23900540"><img alt="DOI 10.5281/zenodo.23900540" src="https://zenodo.org/badge/DOI/10.5281/zenodo.23900540.svg"></a>
</p>

LangSlice is a set of tools that lets a coding agent register histological
brain sections to a [BrainGlobe](https://brainglobe.info) atlas. You describe
the experiment to Claude Code, Codex or Antigravity. Its LangSlice agents order
the sections, place each at its atlas depth and cutting angles, align it in
plane and, if asked, warp it, using DeepSlice, elastix, FireANTs, LDDMM and the
other engines below. They look at every overlay before they move on. You watch
in the LangSlice window and box what is wrong.

<p align="center">
  <img alt="Section images go to LangSlice agents running in Claude Code, Codex or Antigravity, which drive DeepSlice, STalign, emlddmm, FireANTs, elastix and SPOmiAlign; out come the same sections with atlas region outlines" src="https://raw.githubusercontent.com/greenpolo/LangSlice/main/assets/readme_figure.png" width="780">
  <br>
  <sub>Sections: Allen Mouse Brain Connectivity Atlas, Allen Institute for Brain Science (<a href="https://connectivity.brain-map.org">connectivity.brain-map.org</a>).</sub>
</p>

2D sections only. Coronal sections of the Allen mouse atlas are the most
tested case. The agent can be wrong: check every section.

## Install

Windows, macOS or Linux, about 15 GB of disk. An NVIDIA GPU is optional.
Claude Code needs a paid Claude plan; Codex and Antigravity work on their free
plans.

Send this to your agent:

```text
I want to install LangSlice. Read this and follow the steps: https://raw.githubusercontent.com/greenpolo/LangSlice/main/docs/agents/install.md
```

Or by hand, with [Miniforge](https://conda-forge.org/download/):

```bash
conda create -n langslice python=3.11 -y
conda activate langslice
pip install langslice

claude plugin marketplace add greenpolo/LangSlice && claude plugin install langslice@langslice
# or: codex plugin marketplace add greenpolo/LangSlice && codex plugin add langslice@langslice
# or: agy plugin install https://github.com/greenpolo/LangSlice/tree/main/connectors/antigravity
```

On Windows with an NVIDIA GPU, run
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130`
before `pip install langslice`. Then send **Set up LangSlice.** in a new conversation and restart the app.
The [installation page](https://langslice.readthedocs.io/en/latest/getting-started/install.html)
covers the desktop apps, with screenshots.

## Register

Tell your agent where the images are and what you know:

```text
Set up a LangSlice project for my experiment. The images are in
~/exp12/images, one folder per mouse. Coronal sections, Allen mouse atlas,
40 µm thick, every sixth one imaged. DAPI and cFos. M14 has torn sections
near the end.
```

It makes the project and asks for what is missing. Check the brains in the
window (`langslice gui`), then ask it to register them.

<p align="center">
  <img alt="The LangSlice window's Run tab: the script the agent is running in a code panel, the five sagittal mouse sections it is warping with their atlas borders and the regions its words name outlined, its latest words in a bubble listing those regions, a button with the pictures it looked at, and each brain's Placed, Aligned and Warped bars" src="https://raw.githubusercontent.com/greenpolo/LangSlice/main/docs/img/window/run.webp" width="780">
</p>

Results open in [ABBA](https://langslice.readthedocs.io/en/latest/abba.html),
[QuPath](https://langslice.readthedocs.io/en/latest/qupath.html),
[QUINT](https://langslice.readthedocs.io/en/latest/quint.html) (QuickNII,
VisuAlign, PyNutil) and
[DMC-BrainMap](https://langslice.readthedocs.io/en/latest/dmc-brainmap.html).
Given cell tables, every cell gets an atlas position. The
[Tutorial](https://langslice.readthedocs.io/en/latest/register.html) walks
through a project.

Agents can also script LangSlice directly from Python:
[library](https://github.com/greenpolo/LangSlice/blob/main/docs/developers/library.md) ·
[job commands and MCP](https://github.com/greenpolo/LangSlice/blob/main/docs/agents/index.md) ·
[architecture](https://github.com/greenpolo/LangSlice/blob/main/docs/developers/architecture.md).

## Cite

Baughman, N. (2026). *LangSlice: agent-driven registration of histological
brain sections to BrainGlobe atlases* [Computer software]. Zenodo.
[doi:10.5281/zenodo.23900540](https://doi.org/10.5281/zenodo.23900540)
(all versions; **Cite this repository** on GitHub gives BibTeX).

If your agent used these tools, cite them too:

- BrainGlobe Atlas API: Claudi F, et al. *J Open Source Softw* 5, 2668 (2020).
  [doi:10.21105/joss.02668](https://doi.org/10.21105/joss.02668)
- DeepSlice: Carey H, et al. *Nat Commun* 14, 5884 (2023).
  [doi:10.1038/s41467-023-41645-4](https://doi.org/10.1038/s41467-023-41645-4)
- elastix: Klein S, et al. *IEEE Trans Med Imaging* 29, 196–205 (2010).
  [doi:10.1109/TMI.2009.2035616](https://doi.org/10.1109/TMI.2009.2035616);
  Shamonin DP, et al. *Front Neuroinform* 7, 50 (2014).
  [doi:10.3389/fninf.2013.00050](https://doi.org/10.3389/fninf.2013.00050)
- FireANTs: Jena R, et al. *Nat Commun* 17, 4774 (2026).
  [doi:10.1038/s41467-026-72508-3](https://doi.org/10.1038/s41467-026-72508-3)
- SPOmiAlign: Wang Y, et al. *Brief Bioinform* 27, bbag331 (2026).
  [doi:10.1093/bib/bbag331](https://doi.org/10.1093/bib/bbag331)
- STalign (LangSlice's LDDMM follows its method): Clifton K, et al. *Nat Commun* 14, 8123 (2023).
  [doi:10.1038/s41467-023-43915-7](https://doi.org/10.1038/s41467-023-43915-7)
- emlddmm (LangSlice's stack fit follows its method): Tward D, et al. *Nat Commun* 16, 10398 (2025).
  [doi:10.1038/s41467-025-65317-7](https://doi.org/10.1038/s41467-025-65317-7)

And the atlas you registered to; for the Allen mouse atlas, Wang Q, et al.
*Cell* 181, 936–953 (2020).
[doi:10.1016/j.cell.2020.04.007](https://doi.org/10.1016/j.cell.2020.04.007)

BSD-3-Clause. Bugs and questions:
[GitHub issues](https://github.com/greenpolo/LangSlice/issues) or the
[image.sc forum](https://forum.image.sc/).
