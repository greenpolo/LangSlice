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
| Claude | **Claude Code**, the Code tab of the [Claude desktop app](https://claude.com/download) | A paid Claude plan |
| Gemini | **[Antigravity](https://antigravity.google)** | The free tier works |
| ChatGPT | **Codex**, in the [ChatGPT desktop app](https://chatgpt.com/download) | The free plan works |

You ask the app's agent to register a brain. It inspects the anatomy with
LangSlice's tools on your computer, sets positions and cutting angles, aligns
sections in-plane, and optionally fits SyN deformations. It chooses regions
and settings. The app's own account runs the model: LangSlice needs no API key
and no sign-in of its own.

Source images stay unchanged. Work is checkpointed and undoable, with
coordinate and label maps, cell tables placed in the atlas, `registration.json`,
and QuickNII, VisuAlign, ABBA and DMC-BrainMap exports. Coronal sections of the Allen mouse atlas are the most tested case.

## Install

**1. Install LangSlice.** In a terminal with conda ([Miniforge](https://conda-forge.org/download/)):

```bash
conda create -n langslice python=3.11 -y
conda activate langslice
pip install langslice
```

**2. Add the LangSlice plugin to your app.** The
[installation guide](https://langslice.readthedocs.io/en/latest/getting-started/install.html#connect-your-ai-app)
shows where to click in each app, with screenshots. If you also have your
app's command-line tool, these lines do the same:

```bash
# Claude Code
claude plugin marketplace add greenpolo/LangSlice
claude plugin install langslice@langslice

# Antigravity
agy plugin install https://github.com/greenpolo/LangSlice/tree/main/connectors/antigravity

# Codex
codex plugin marketplace add greenpolo/LangSlice
codex plugin add langslice@langslice
```

**3. Finish in the app.** In a new conversation, send **Set up LangSlice.**,
allow the changes it asks for, then quit the app and open it again.

Or let your app do all of it. Send it this:

```text
I want to install LangSlice. Read this and follow the steps: https://raw.githubusercontent.com/greenpolo/LangSlice/main/docs/agents/install.md
```

From the source instead: download and extract it, open a terminal in the
folder with `environment.yml`, and run `conda env create -f environment.yml`.
On Windows, run the commands in Miniforge Prompt. Python 3.11 is required.
Atlases are downloaded by BrainGlobe on first use into the user's
`.brainglobe` folder. The environment includes the deformable engine
(FireANTs on torch) and the MCP server. On Windows with an NVIDIA GPU, install
PyTorch's CUDA build as the
[installation guide](https://langslice.readthedocs.io/en/latest/getting-started/install.html)
shows.

## Register a brain

Put one brain's section images in a folder, start a new conversation in your
app, and say what to register and what you know:

```text
Register the brain in /data/brains/M04. Coronal sections, Allen mouse atlas. The images are 0.65 µm per pixel. The sections are 40 µm thick and every sixth one was kept.
```

Then check every section's overlay: the agent can be wrong.
[Register a brain](https://langslice.readthedocs.io/en/latest/register.html)
covers what to prepare, how to check and correct a result, and the files you
get.

## More

- **[ABBA](https://github.com/greenpolo/LangSlice/blob/main/docs/abba.md):** export a registration as an ABBA project
  and open it with ABBA's Load State.
- **[For agents](https://github.com/greenpolo/LangSlice/blob/main/docs/agents/index.md):** the job commands and the MCP
  server an agent in Claude Code, Antigravity or Codex drives.
- **[Python](https://github.com/greenpolo/LangSlice/blob/main/docs/developers/library.md):** coding agents can open a job and write their
  own workflows using the same tools.

[Tools](https://github.com/greenpolo/LangSlice/blob/main/docs/tools.md) ·
[Tool plugins](https://github.com/greenpolo/LangSlice/blob/main/docs/developers/plugins.md) ·
[File formats](https://github.com/greenpolo/LangSlice/blob/main/docs/reference/file_formats.md) ·
[Architecture](https://github.com/greenpolo/LangSlice/blob/main/docs/developers/architecture.md) ·
[Full documentation](https://langslice.readthedocs.io)

## Citation and license

Cite LangSlice with its DOI, [10.5281/zenodo.23900540](https://doi.org/10.5281/zenodo.23900540)
(all versions; Zenodo lists a DOI for each release), or the metadata in [`CITATION.cff`](https://github.com/greenpolo/LangSlice/blob/main/CITATION.cff) (GitHub's "Cite this
repository" button). BSD-3-Clause; see [`LICENSE`](https://github.com/greenpolo/LangSlice/blob/main/LICENSE).
