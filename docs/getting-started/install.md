# Installation

LangSlice runs on Windows, macOS and Linux and needs about 15 GB of disk,
atlas included. An NVIDIA GPU is optional and speeds up deformable fits.

## Option 1: Let your agent install it (recommended)

In Claude Code, Codex or Antigravity, send:

```{code-block} text
:class: ls-copy-box

I want to install LangSlice. Read this and follow the steps: https://raw.githubusercontent.com/greenpolo/LangSlice/main/docs/agents/install.md
```

On Windows, Claude Code needs [Git for Windows](https://git-scm.com/downloads/win)
first. To get one of the apps, see [Connect your AI app](#2-connect-your-ai-app).

## Option 2: Install it yourself

### 1. Install LangSlice

Install [Miniforge](https://conda-forge.org/download/) in a path without
spaces or non-ASCII letters. In a terminal (on Windows, **Miniforge Prompt**),
run:

```bash
git clone https://github.com/greenpolo/LangSlice.git
cd LangSlice
conda env create -f environment.yml
conda activate langslice
langslice version
```

Without `git`, unzip
[the source archive](https://github.com/greenpolo/LangSlice/archive/refs/heads/main.zip)
and run the last three lines in its folder.

**Windows with an NVIDIA GPU:** `pip` installs a CPU-only PyTorch. Replace it
with the CUDA build:

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cuXXX
```

For `cuXXX`, take the highest that [PyTorch lists](https://download.pytorch.org/whl/torch/)
for Python 3.11, not above the CUDA version `nvidia-smi` shows. Also
[turn on long paths](../troubleshooting.md#windows-a-path-is-too-long).

**To update:** `git pull` (or unzip a fresh copy), `conda activate langslice`,
then `pip install .` in the folder.

### 2. Connect your AI app

::::{tab-set}

:::{tab-item} Claude Code
The **Code** tab of the Claude desktop app, or Claude Code in a terminal.
Needs a paid Claude plan; on Windows, install
[Git for Windows](https://git-scm.com/downloads/win) first.

1. Install [Claude](https://claude.com/download) and sign in. Open **Code**,
   then **Local ‣ Select folder…** and pick a folder to work in.

   ```{image} img/claude-code-tab.png
   :alt: The Claude app on the Code tab, with the Code button at the top left and the Local and Select folder buttons above the message box marked.
   :class: ls-shot
   ```

2. **Customize ‣ Plugins ‣ Add ‣ Add marketplace**.

   ```{image} img/claude-plugins-add-menu.png
   :alt: The Customize page with Customize, the Plugins tab, the Add button and the menu item Add marketplace marked.
   :class: ls-shot
   ```

3. **Add from a repository**.

   ```{image} img/claude-add-marketplace.png
   :alt: The Add marketplace window with two choices; Add from a repository is marked.
   :class: ls-shot
   ```

4. **URL:** `greenpolo/LangSlice`, then **Sync**.

   ```{image} img/claude-marketplace-url.png
   :alt: The Add marketplace window with a warning to add only trusted marketplaces, and the URL field marked.
   :class: ls-shot
   ```

5. Install **LangSlice** from the plugin list.
6. In a new session, send **Set up LangSlice.** and allow each change. Until
   then, Claude may say LangSlice's server failed to start.
7. Quit the app fully and reopen it.

With the `claude` command-line tool (the desktop app does not install it),
this replaces steps 2 to 5:

```bash
claude plugin marketplace add greenpolo/LangSlice
claude plugin install langslice@langslice
```
:::

:::{tab-item} Antigravity
The Antigravity desktop app or Antigravity CLI, with Gemini models. The free
tier works.

1. Install [Antigravity](https://antigravity.google) and sign in with Google.
2. **New Conversation**, type `/plugin` and pick **plugin**.

   ```{image} img/antigravity-plugin-skill.png
   :alt: The message box with /plugin typed and the list of matching skills above it; the plugin skill is marked.
   :class: ls-shot
   ```

3. After **plugin**, send:

   ```text
   Please install this plugin: https://github.com/greenpolo/LangSlice/tree/main/connectors/antigravity
   ```

   ```{image} img/antigravity-install-message.png
   :alt: The message box holding the plugin skill followed by the install request with LangSlice's GitHub address.
   :class: ls-shot
   ```

4. Once it is installed, quit Antigravity fully and reopen it.
5. In a new conversation, send **Set up LangSlice.** and allow each change.
6. Quit Antigravity fully and reopen it.

With Antigravity CLI (`agy`), this replaces steps 2 and 3:

```bash
agy plugin install https://github.com/greenpolo/LangSlice/tree/main/connectors/antigravity
```
:::

:::{tab-item} Codex
**Codex** in the ChatGPT desktop app, or Codex CLI. The free plan works.

1. Install [ChatGPT](https://chatgpt.com/download), sign in, and open
   **Codex ‣ New chat**.

   ```{image} img/codex-new-chat.png
   :alt: Codex with New chat marked at the top of the left-hand column, and the message box at the bottom.
   :class: ls-shot
   ```

2. The plugins icon on the left, then **Add ‣ Add a marketplace**.

   ```{image} img/codex-plugins-add-menu.png
   :alt: The Plugins page with the plugins icon, the Add button and the menu item Add a marketplace marked.
   :class: ls-shot
   ```

3. **Source:** `greenpolo/LangSlice`. Leave the rest and click
   **Add marketplace**.

   ```{image} img/codex-add-marketplace-form.png
   :alt: The Add plugin marketplace form with the Source field marked; Git ref and Sparse paths below it are left as they are.
   :class: ls-shot
   ```

4. Install **LangSlice** from the plugins.
5. In a new chat, send **Set up LangSlice.** and let Codex write outside the
   project.
6. Quit the app fully and reopen it.

With Codex CLI (`codex`), this replaces steps 2 to 4:

```bash
codex plugin marketplace add greenpolo/LangSlice
codex plugin add langslice@langslice
```
:::

::::

### 3. Check the connection

In a new conversation, send:

```text
Call LangSlice's start_job tool with no arguments and tell me what it says.
```

It should say it needs a brain's folder. If the app has no LangSlice tools,
see [Troubleshooting](../troubleshooting.md#the-app-cannot-start-langslice).

### 4. Open the window

Run `langslice gui` in a new terminal, then follow
[Register brains](../register.md).
