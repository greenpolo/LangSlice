# Installation

Windows, macOS or Linux, about 15 GB of disk. An NVIDIA GPU is optional.

## Option 1: Ask your agent (recommended)

Send this to Claude Code, Codex or Antigravity:

```{code-block} text
:class: ls-copy-box

I want to install LangSlice. Read this and follow the steps: https://raw.githubusercontent.com/greenpolo/LangSlice/main/docs/agents/install.md
```

## Option 2: Install it yourself

### 1. Install LangSlice

With [Miniforge](https://conda-forge.org/download/) installed:

::::{tab-set}

:::{tab-item} Default
```bash
conda create -n langslice python=3.11 -y
conda activate langslice
pip install langslice
```
:::

:::{tab-item} Windows with an NVIDIA GPU
```bash
conda create -n langslice python=3.11 -y
conda activate langslice
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install langslice
```
:::

::::

On Windows, [turn on long paths](../troubleshooting.md#windows-a-path-is-too-long)
first.

(connect-your-ai-app)=
### 2. Connect your AI app

::::{tab-set}

:::{tab-item} Claude Code
Needs a paid Claude plan, and on Windows
[Git for Windows](https://git-scm.com/downloads/win).

```bash
claude plugin marketplace add greenpolo/LangSlice
claude plugin install langslice@langslice
```

In the desktop app instead:

1. Open the **Code** tab and select a folder.

   ```{image} img/claude-code-button.png
   :alt: The top of the Claude app's sidebar, with the Code button at the top marked.
   :class: ls-shot
   :width: 180px
   ```

   ```{image} img/claude-code-folder.png
   :alt: The Code tab's message box, with the Local and Select folder buttons above it marked.
   :class: ls-shot
   :width: 470px
   ```

2. **Customize ‣ Plugins ‣ Add ‣ Add marketplace ‣ Add from a repository**.

   ```{image} img/claude-plugins-add-menu.png
   :alt: The Customize page with Customize, the Plugins tab, the Add button and the menu item Add marketplace marked.
   :class: ls-shot
   :width: 100%
   ```

3. Enter `greenpolo/LangSlice`, **Sync**, and install **LangSlice**.

   ```{image} img/claude-marketplace-url.png
   :alt: The Add marketplace window with a warning to add only trusted marketplaces, and the URL field marked.
   :class: ls-shot
   :width: 430px
   ```
:::

:::{tab-item} Antigravity
The free tier works.

```bash
agy plugin install https://github.com/greenpolo/LangSlice/tree/main/connectors/antigravity
```

In the desktop app instead, type `/plugin`, pick **plugin**, and send:

```text
Please install this plugin: https://github.com/greenpolo/LangSlice/tree/main/connectors/antigravity
```

```{image} img/antigravity-install-message.png
:alt: The message box holding the plugin skill followed by the install request with LangSlice's GitHub address.
:class: ls-shot
```

Restart Antigravity once it is installed.
:::

:::{tab-item} Codex
The free plan works.

```bash
codex plugin marketplace add greenpolo/LangSlice
codex plugin add langslice@langslice
```

In the ChatGPT desktop app instead:

1. **Codex ‣ Plugins ‣ Add ‣ Add a marketplace**.

   ```{image} img/codex-plugins-add-menu.png
   :alt: The Plugins page with the plugins icon, the Add button and the menu item Add a marketplace marked.
   :class: ls-shot
   ```

2. Enter `greenpolo/LangSlice` as **Source**, then install **LangSlice**.

   ```{image} img/codex-add-marketplace-form.png
   :alt: The Add plugin marketplace form with the Source field marked; Git ref and Sparse paths below it are left as they are.
   :class: ls-shot
   :width: 400px
   ```
:::

::::

Then, in a new conversation, send **Set up LangSlice.**, allow its changes,
and restart the app.

### 3. Open the window

Run `langslice gui` and go on to the [Tutorial](../register.md).

## For developers

With [uv](https://docs.astral.sh/uv/getting-started/installation/), at the
versions in `uv.lock` and the CUDA build that fits your GPU:

```bash
git clone https://github.com/greenpolo/LangSlice.git
cd LangSlice
uv venv --python 3.11 .venv
uv export --frozen --extra dev --no-hashes --no-emit-project -o lock.txt
uv pip install -r lock.txt --torch-backend=auto
uv pip install --no-deps -e .
```

Checks and conventions are in
[CONTRIBUTING.md](https://github.com/greenpolo/LangSlice/blob/main/CONTRIBUTING.md).
