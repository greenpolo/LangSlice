# Install LangSlice: instructions for an AI agent

The user sent you here to install LangSlice on their computer and connect it
to the app you run in. LangSlice registers brain-section images to brain
atlases. It is a Python package that runs in a conda environment named
`langslice`; the app reaches it through LangSlice's plugin.

Do the steps in order and run every check. When a check fails, show the user
the error, then fix it or stop. Ask the user before you install Miniforge or
remove anything. Several steps download from the internet and write outside
your workspace: ask for approval when your sandbox refuses. Tell the user what
each long step is doing; the install downloads several gigabytes.

Never put Miniforge, the conda environment or the LangSlice source inside your
workspace, a scratchpad, a sandbox or the app's own folders (such as `.codex`,
`.claude` or `.gemini`). Use the user's own conda installation or standard
per-user home folders, so the user can find and keep them.

## 1. Look for an existing install

Run `langslice version` (find it first with `command -v langslice` on macOS and
Linux, `where.exe langslice` on Windows). If it prints a version, LangSlice is
installed: tell the user, offer the update below, and go to step 6.

## 2. Find conda

LangSlice needs Python 3.11 exactly. The conda environment brings its own
Python, so other Pythons on the computer do not matter.

Find a conda (Miniforge, Miniconda, Anaconda or Mambaforge). An app's shell
often has not loaded conda, so when `conda --version` fails, look further:

- macOS and Linux: ask the user's own shell, `"$SHELL" -ilc 'echo $CONDA_EXE'`;
  else look for `bin/conda` under `~/miniforge3`, `~/mambaforge`,
  `~/miniconda3`, `~/anaconda3`, `/opt/conda`,
  `/opt/homebrew/Caskroom/miniforge/base` and
  `/usr/local/Caskroom/miniforge/base`.
- Windows: `Scripts\conda.exe` under `miniforge3`, `mambaforge`, `miniconda3`
  and `anaconda3`, in `%USERPROFILE%`, `%LOCALAPPDATA%\Programs` (where the
  installer's window puts a per-user install; letter case does not matter),
  `%LOCALAPPDATA%` and `%ProgramData%`.

Use its full path wherever `conda` appears below.

If there is none (even if the user has no Python installed), ask the user
where their conda is, if they have one, or whether you may install Miniforge,
the free conda installer of the conda-forge community, into their home folder
(the standard per-user place). It needs no administrator rights. Never install
Miniforge inside your workspace, a scratchpad, a sandbox or the app's own
folders. With their yes:

- macOS and Linux:

  ```bash
  curl -fsSLo Miniforge3.sh "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  bash Miniforge3.sh -b -p "$HOME/miniforge3"
  ```

  conda is then `~/miniforge3/bin/conda`.
- Windows, in PowerShell (from Git Bash, pass each line in single quotes to
  `powershell.exe -NoProfile -Command`):

  ```powershell
  curl.exe -fsSLo Miniforge3-Windows-x86_64.exe https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe
  Start-Process -Wait .\Miniforge3-Windows-x86_64.exe -ArgumentList "/InstallationType=JustMe", "/RegisterPython=0", "/S", "/D=$env:USERPROFILE\miniforge3"
  ```

  conda is then `%USERPROFILE%\miniforge3\Scripts\conda.exe`. Miniforge fails
  in a folder whose path holds spaces or non-ASCII letters: if the home
  folder's does, ask the user for another folder they keep (such as
  `C:\miniforge3`, never inside your workspace or the app's folders).

Delete the installer afterwards. Do not run `conda init`: LangSlice does not
need it, and the setup skill of step 6 adds only LangSlice's own folder to
`PATH`.

On Windows, check that long paths are on: a deformation's files have paths
longer than 260 characters.

```powershell
(Get-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem).LongPathsEnabled
```

If it does not print `1`, tell the user. Turning it on needs an
administrator: in PowerShell run as administrator,
`Set-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem LongPathsEnabled 1`.

## 3. Make the environment

If `conda env list` already shows `langslice`, ask the user whether to update
it (below) or to remove it (`conda env remove -n langslice -y`) and make it
again.

Create the environment by name (`-n langslice`) with the user's conda so it
lives alongside their other conda environments. Never pass `-p` to put an
environment inside your workspace, a scratchpad, a sandbox or the app's own
folders.

```bash
conda create -n langslice python=3.11 -y
conda run -n langslice python -c "import sys; print(sys.executable)"
```

The second command prints the environment's Python, `PY` below.

## 4. Install LangSlice

On Windows with an NVIDIA GPU (`nvidia-smi` prints a table), first install
PyTorch's CUDA build, because the PyTorch that pip installs on Windows runs on
the processor only. Take the highest `cuXXX` that
<https://download.pytorch.org/whl/torch/> offers for this Python and that is
not above the CUDA version `nvidia-smi` shows:

```bash
PY -m pip install torch --index-url https://download.pytorch.org/whl/cuXXX
```

Then, on every system, install from source (LangSlice is not on PyPI). Put it
in a permanent folder in the user's home folder, such as `~/LangSlice`
(Windows `%USERPROFILE%\LangSlice`), or ask where they want it. Never put it
inside your workspace, a scratchpad, a sandbox or the app's own folders. Run
`git clone https://github.com/greenpolo/LangSlice.git`, or download and unzip
<https://github.com/greenpolo/LangSlice/archive/refs/heads/main.zip>. Then:

```bash
PY -m pip install "FOLDER"
```

It downloads several gigabytes, PyTorch among them, and can take half an
hour: run it in the background or with your longest time limit, and check
that it finished. It installs everything LangSlice has, the engines and
the MCP server among them.

## 5. Check

`langslice` sits beside `PY` (on Windows, in the `Scripts`
folder beside it). Run it by its full path:

```bash
langslice version
langslice job --help
```

The first prints `langslice 0.2.0` or a later version. The second prints the usage of the job commands.

## 6. Connect the app

Install LangSlice's plugin in the app you run in. The terminal commands below
work only when the app's command-line tool (`claude`, `agy` or `codex`) is
installed:

| App | Commands |
|---|---|
| Claude desktop app or Claude Code | `claude plugin marketplace add greenpolo/LangSlice`, then `claude plugin install langslice@langslice` |
| Antigravity desktop app or Antigravity CLI | `agy plugin install https://github.com/greenpolo/LangSlice/tree/main/connectors/antigravity` |
| ChatGPT desktop app or Codex CLI | `codex plugin marketplace add greenpolo/LangSlice`, then `codex plugin add langslice@langslice` |

If the command is not found (for example in a desktop app without its
command-line tool), ask the user to install the plugin from the app's menus,
as the Installation page shows for their app
(<https://langslice.readthedocs.io/en/latest/getting-started/install.html#connect-your-ai-app>),
and wait until they say it is done. LangSlice's plugins are for these three
apps: in another app, tell the user so and stop here.

Then set LangSlice up yourself, in this conversation. The app loads a new
plugin only when it starts, so its skills are not yours yet: read the
plugin's setup skill, `skills/setup/SKILL.md` in the installed plugin, and do
its steps. The plugin is under `~/.codex/plugins/cache/langslice/`,
`~/.claude/plugins/cache/langslice/` or `~/.gemini/config/plugins/langslice/`
(on Windows, in `%USERPROFILE%`). The same skill is on GitHub at
`https://raw.githubusercontent.com/greenpolo/LangSlice/main/connectors/APP/skills/setup/SKILL.md`,
with `codex`, `claude-code` or `antigravity` for `APP`.

The skill ends by telling the user to quit and reopen the app and how to test
the connection. Tell them that, and list the exact path of everything you
installed or changed: Miniforge (if you installed it), the `langslice` conda
environment, the LangSlice source folder, and any PATH or app settings files.

## Update

Update the folder (`git pull`, or a new download), then run
step 4's source install again. Then update the plugin and restart the app:

- Codex: `codex plugin marketplace upgrade`, then the setup skill again,
  which copies the plugin's agents and rules.
- Claude Code: `claude plugin marketplace update langslice`, then
  `claude plugin update langslice@langslice`.
- Antigravity: the `agy plugin install` command of step 6 again.
