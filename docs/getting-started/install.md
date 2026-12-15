# Installation

LangSlice runs on Windows, macOS and Linux with Python 3.11. It takes about
15 GB of disk space, with the atlas it downloads on first use. An NVIDIA GPU
is optional and makes deformable fits faster.

[Tell your agent to install it](#option-1-tell-your-agent-to-install-it-recommended) (recommended), or [install it yourself](#option-2-install-it-yourself).

## Option 1: Tell your agent to install it (recommended)

Open your AI app (the **Code** tab in the Claude desktop app, **Codex** in the
ChatGPT desktop app, or a new conversation in Antigravity) and send:

```{code-block} text
:class: ls-copy-box

I want to install LangSlice. Read this and follow the steps: https://raw.githubusercontent.com/greenpolo/LangSlice/main/docs/agents/install.md
```

On Windows, the Claude desktop app's **Code** tab needs
[Git for Windows](https://git-scm.com/downloads/win) first. If you do not have
one of the three apps installed yet, download one from the tabs below first.

## Option 2: Install it yourself

### 1. Install LangSlice

Install conda with [Miniforge](https://conda-forge.org/download/) if you do
not have it. Put it in a folder whose path has no spaces or non-ASCII letters.

Open a terminal (on Windows, **Miniforge Prompt** from the Start menu) in a
folder you keep, such as your home folder, and run:

```bash
git clone https://github.com/greenpolo/LangSlice.git
cd LangSlice
conda env create -f environment.yml
conda activate langslice
```

Without `git`, download and unzip
<https://github.com/greenpolo/LangSlice/archive/refs/heads/main.zip> into a
folder you keep, open a terminal there, and run the last two lines. Check the
install with `langslice version`.

On Windows with an NVIDIA GPU, the PyTorch that `pip` installs uses the
processor only. With the `langslice` environment active, replace it with
PyTorch's CUDA build:

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cuXXX
```

Take the highest `cuXXX` that <https://download.pytorch.org/whl/torch/>
offers for Python 3.11 and that is not above the CUDA version `nvidia-smi`
shows. On Windows, also turn long paths on
(see [Troubleshooting](../troubleshooting.md#windows-a-path-is-too-long)).

To update later, update the LangSlice folder (`git pull`, or unzip a fresh
download), run `conda activate langslice`, and run `pip install .` in that
folder.

### 2. Connect your AI app

::::{tab-set}

:::{tab-item} Claude Code
Use the **Code** tab of the Claude desktop app, or Claude Code in a terminal.
It needs a paid Claude plan. On Windows, install
[Git for Windows](https://git-scm.com/downloads/win) first.

1. Install the Claude desktop app from <https://claude.com/download> and sign
   in. Click the **Code** tab (`</>`), then, above the message box, **Local**
   and **Select folder…**, and pick a folder to work in.

   ```{image} img/claude-code-tab.png
   :alt: The Claude app on the Code tab, with the Code button at the top left and the Local and Select folder buttons above the message box marked.
   :class: ls-shot
   ```

2. Click **Customize**, then **Plugins**, **Add** and **Add marketplace**.

   ```{image} img/claude-plugins-add-menu.png
   :alt: The Customize page with Customize, the Plugins tab, the Add button and the menu item Add marketplace marked.
   :class: ls-shot
   ```

3. Click **Add from a repository**.

   ```{image} img/claude-add-marketplace.png
   :alt: The Add marketplace window with two choices; Add from a repository is marked.
   :class: ls-shot
   ```

4. In **URL**, type `greenpolo/LangSlice` and click **Sync**.

   ```{image} img/claude-marketplace-url.png
   :alt: The Add marketplace window with a warning to add only trusted marketplaces, and the URL field marked.
   :class: ls-shot
   ```

5. Find **LangSlice** in the list of plugins and install it.
6. In a new session, send **Set up LangSlice.** and allow each change it asks
   for. Until setup is done, Claude may say that LangSlice's server failed to
   start.
7. Quit the app completely and open it again.

If you also installed the `claude` command-line tool (the Claude desktop app
bundles its own copy and does not install `claude`), run this in a terminal
instead of steps 2 to 5:

```bash
claude plugin marketplace add greenpolo/LangSlice
claude plugin install langslice@langslice
```
:::

:::{tab-item} Antigravity
Use the Antigravity desktop app or Antigravity CLI (Google's app for AI
agents, with Gemini models). The free tier works.

1. Install Antigravity from <https://antigravity.google> and sign in with your
   Google account.
2. Click **New Conversation**, type `/plugin` in the message box, and pick
   **plugin** from the list.

   ```{image} img/antigravity-plugin-skill.png
   :alt: The message box with /plugin typed and the list of matching skills above it; the plugin skill is marked.
   :class: ls-shot
   ```

3. After **plugin**, type this message and send it:

   ```text
   Please install this plugin: https://github.com/greenpolo/LangSlice/tree/main/connectors/antigravity
   ```

   ```{image} img/antigravity-install-message.png
   :alt: The message box holding the plugin skill followed by the install request with LangSlice's GitHub address.
   :class: ls-shot
   ```

4. When Antigravity says the plugin is installed, quit it completely and open
   it again.
5. In a new conversation, send **Set up LangSlice.** and allow each change it
   asks for.
6. Quit Antigravity completely and open it again.

If you also installed Antigravity CLI (`agy`), run this in a terminal instead
of steps 2 and 3:

```bash
agy plugin install https://github.com/greenpolo/LangSlice/tree/main/connectors/antigravity
```
:::

:::{tab-item} Codex
Use **Codex** in the ChatGPT desktop app, or Codex CLI in a terminal. The free
plan works.

1. Install the ChatGPT desktop app from <https://chatgpt.com/download>, sign
   in, and choose **Codex**, then **New chat**.

   ```{image} img/codex-new-chat.png
   :alt: Codex with New chat marked at the top of the left-hand column, and the message box at the bottom.
   :class: ls-shot
   ```

2. Click the plugins icon in the column of icons on the left, then **Add** and
   **Add a marketplace**.

   ```{image} img/codex-plugins-add-menu.png
   :alt: The Plugins page with the plugins icon, the Add button and the menu item Add a marketplace marked.
   :class: ls-shot
   ```

3. In **Source**, type `greenpolo/LangSlice`, leave the other fields as they
   are, and click **Add marketplace**.

   ```{image} img/codex-add-marketplace-form.png
   :alt: The Add plugin marketplace form with the Source field marked; Git ref and Sparse paths below it are left as they are.
   :class: ls-shot
   ```

4. Search the plugins for `LangSlice` and install it.
5. In a new chat, send **Set up LangSlice.** and let Codex write outside the
   project when it asks.
6. Quit the app completely and open it again.

If you also installed Codex CLI (`codex`), run this in a terminal instead of
steps 2 to 4:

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

LangSlice answers that it needs a brain's folder. If the app has no
LangSlice tools instead, see
[Troubleshooting](../troubleshooting.md#the-app-cannot-start-langslice).

### 4. Open the window

In a new terminal (on Windows, Command Prompt or PowerShell), run
`langslice gui`. The LangSlice window opens on its Projects page;
[Register brains](../register.md) goes on from there.
