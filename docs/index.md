# LangSlice

% The ASCII hero (_includes/ascii_hero.html, _static/hero_section.webp) is generated; do not edit it by hand.

```{raw} html
:file: _includes/ascii_hero.html
```

:::{container} ls-lead
LangSlice is a set of tools that lets AI agents register brain slices to
neuroanatomical atlases.
:::

:::{container} ls-subtext
Only 2D histological sections for now; 3D volumes may come later. That said,
modern agents are capable enough that they could probably register a 3D
volume with LangSlice as it is.
:::

## Supported agents

- [Claude Code](https://code.claude.com/docs/en/setup)
- [Antigravity](https://antigravity.google/download)
- [Codex](https://developers.openai.com/codex/cli/)

## Quickstart

- [Installation](getting-started/install.md)
- [Tutorial](register.md)

## Cite LangSlice

Baughman, N. (2026). *LangSlice: VLM-driven registration of histological brain
sections to BrainGlobe atlases* (version 0.2.1) [Computer software]. Zenodo.
<https://doi.org/10.5281/zenodo.23900540>

BibTeX: **Cite this repository** on GitHub.

% The left bar of every page lists these, one group per caption; `self` is this
% page, listed as Overview.

```{toctree}
:caption: Get started
:hidden:

Overview <self>
getting-started/install
register
```

```{toctree}
:caption: Integrations
:hidden:

abba
quint
qupath
fiji
napari
dmc-brainmap
verso
```

```{toctree}
:caption: Reference
:hidden:

tools
troubleshooting
design
```
