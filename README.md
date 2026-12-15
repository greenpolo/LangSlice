<p align="center">
  <img alt="LangSlice" src="https://raw.githubusercontent.com/greenpolo/LangSlice/main/assets/logo/banner_black.svg" width="780">
</p>

<p align="center">
  <a href="https://github.com/greenpolo/LangSlice/blob/main/LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/License-BSD%203--Clause-blue.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-blue.svg"></a>
  <a href="https://github.com/greenpolo/LangSlice/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/greenpolo/LangSlice/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://langslice.readthedocs.io"><img alt="Documentation Status" src="https://readthedocs.org/projects/langslice/badge/?version=latest"></a>
  <a href="https://doi.org/10.5281/zenodo.23900540"><img alt="DOI 10.5281/zenodo.23900540" src="https://zenodo.org/badge/DOI/10.5281/zenodo.23900540.svg"></a>
</p>

<p align="center">
  <em>Agent-driven registration of histological brain sections to BrainGlobe atlases.</em>
</p>

<p align="center">
  <img alt="Two brain sections go to the LangSlice Agent, which runs on Claude, GPT or Gemini and drives DeepSlice, STalign, emlddmm, FireANTs, elastix and SPOmiAlign; out come the same sections with atlas region outlines" src="https://raw.githubusercontent.com/greenpolo/LangSlice/main/assets/readme_figure.png" width="780">
  <br>
  <sub>Sections: Allen Mouse Brain Connectivity Atlas, Allen Institute for Brain Science (<a href="https://connectivity.brain-map.org">connectivity.brain-map.org</a>).</sub>
</p>

LangSlice registers a stack of histology sections to a
[BrainGlobe](https://brainglobe.info) atlas, inside the AI app you already use:

| You use | LangSlice runs in | Plan |
|---|---|---|
| Claude | [Claude desktop app](https://claude.com/download) or Claude Code | A paid Claude plan |
| Gemini | [Antigravity desktop app](https://antigravity.google) or Antigravity CLI | The free tier works |
| ChatGPT | [ChatGPT desktop app](https://chatgpt.com/download) or Codex CLI | The free plan works |

Coronal sections of the Allen mouse atlas are the most tested case.

## Install

### Option 1: Tell your agent to install it (recommended)

Open your app (the **Code** tab in the Claude desktop app, **Codex** in the
ChatGPT desktop app, or a new conversation in Antigravity) and send:

```text
I want to install LangSlice. Read this and follow the steps: https://raw.githubusercontent.com/greenpolo/LangSlice/main/docs/agents/install.md
```

On Windows, the Claude desktop app's **Code** tab needs
[Git for Windows](https://git-scm.com/downloads/win) first.

### Option 2: Install it yourself

**1. Create the conda environment.** Install
[Miniforge](https://conda-forge.org/download/) if you do not have conda.
Download LangSlice (`git clone https://github.com/greenpolo/LangSlice.git`, or
download and unzip
[the source archive](https://github.com/greenpolo/LangSlice/archive/refs/heads/main.zip))
into a folder you keep. Open a terminal in that folder (on Windows, **Miniforge
Prompt**) and run:

```bash
conda env create -f environment.yml
```

On Windows with an NVIDIA GPU, install PyTorch's CUDA build as the
[installation guide](https://langslice.readthedocs.io/en/latest/getting-started/install.html)
shows.

**2. Add the LangSlice plugin to your app.** The
[installation guide](https://langslice.readthedocs.io/en/latest/getting-started/install.html#connect-your-ai-app)
shows where to click in each desktop app, with screenshots. If you also
installed your app's command-line tool (`claude`, `agy` or `codex`), run:

```bash
# Claude Code
claude plugin marketplace add greenpolo/LangSlice
claude plugin install langslice@langslice

# Antigravity CLI
agy plugin install https://github.com/greenpolo/LangSlice/tree/main/connectors/antigravity

# Codex CLI
codex plugin marketplace add greenpolo/LangSlice
codex plugin add langslice@langslice
```

**3. Finish in the app.** In a new conversation, send **Set up LangSlice.**,
allow the changes it asks for, then quit the app and open it again.

## Register brains

Run `langslice gui` to open the LangSlice window. Make a project for the
experiment, add the section images, sort them into brains, say what you know
(atlas, section thickness and interval, anything wrong with a brain) and give
the brains to agents. **Copy prompt** gives one line to send in Claude Code,
Codex or Antigravity, and the agents start. The window shows what they do,
and its **Review** lets you box what is wrong on a section and hand the
comments to the agent.

<p align="center">
  <img alt="The LangSlice window's Run page: four brains across the top, an agent warping five sections with FireANTs on the left above its activity log, and the sections it works on with their atlas outlines" src="docs/img/window/run.webp" width="780">
</p>

You can also skip the window and tell your agent what to register:

```text
Register the brains in /data/exp12. Coronal sections, Allen mouse atlas. The sections are 40 µm thick and every sixth one was kept.
```

Then check every section's overlay: the agent can be wrong.
[Register brains](https://langslice.readthedocs.io/en/latest/register.html)
walks through the window step by step, with what to prepare, how to check and
correct a result, and the files you get.

## More

- **[ABBA](https://github.com/greenpolo/LangSlice/blob/main/docs/abba.md):** export a registration as an ABBA project
  and open it with ABBA's Load State.
- **[For agents](https://github.com/greenpolo/LangSlice/blob/main/docs/agents/index.md):** the job commands and the MCP
  server an agent in Claude Code, Antigravity or Codex drives.
- **[Python](https://github.com/greenpolo/LangSlice/blob/main/docs/developers/library.md):** coding agents can open a job and write their
  own workflows using the same tools.

[Tools](https://github.com/greenpolo/LangSlice/blob/main/docs/tools.md) ·
[File formats](https://github.com/greenpolo/LangSlice/blob/main/docs/reference/file_formats.md) ·
[Architecture](https://github.com/greenpolo/LangSlice/blob/main/docs/developers/architecture.md) ·
[Full documentation](https://langslice.readthedocs.io)

## Citation and license

Cite LangSlice with its DOI, [10.5281/zenodo.23900540](https://doi.org/10.5281/zenodo.23900540)
(all versions; Zenodo lists a DOI for each release), or the metadata in [`CITATION.cff`](https://github.com/greenpolo/LangSlice/blob/main/CITATION.cff) (GitHub's "Cite this
repository" button). BSD-3-Clause; see [`LICENSE`](https://github.com/greenpolo/LangSlice/blob/main/LICENSE).

LangSlice's LDDMM uses STalign's method (LDDMM with an EM weighting of each section pixel as
tissue, background or artifact), written anew in LangSlice, not STalign's code: cite
Clifton K, Anant M, Aihara G, et al. STalign: Alignment of spatial transcriptomics data using
diffeomorphic metric mapping. *Nat Commun* 14, 8123 (2023),
[doi:10.1038/s41467-023-43915-7](https://doi.org/10.1038/s41467-023-43915-7). Its stack fit uses
emlddmm's method (its slice-matching fit of serial sections), written anew in LangSlice, not
emlddmm's code: cite Tward D, et al. Diffeomorphic
registration with intensity transformation and missing data: application to 3D digital
pathology of Alzheimer's disease. *Front Neurosci* 14, 52 (2020),
[doi:10.3389/fnins.2020.00052](https://doi.org/10.3389/fnins.2020.00052).
