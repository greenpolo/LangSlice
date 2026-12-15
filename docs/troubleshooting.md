# Troubleshooting

Messages from a registration usually reach you through your agent, which may
reword them.

## The terminal does not know `langslice`

Run `conda activate langslice` in that terminal. On Windows, do it in
Miniforge Prompt (in the Start menu): other terminals do not know `conda`.
Once your AI app has set LangSlice up, `langslice` works in every new
terminal without it.

## The app cannot start LangSlice

The app says LangSlice's server failed to start, or its agent has no
LangSlice tools, asks permission before every tool, or stops a tool after a
minute. In a new conversation, send **Set up LangSlice.**, then quit the app
completely and open it again (see [Installation](getting-started/install.md)).

## The first registration waits a long time before anything happens

LangSlice is downloading the atlas: about 2 GB for the Allen mouse atlas at
25 µm, with the Nissl image it borrows for that atlas. It does this once per
atlas.

## The LangSlice window does not open

`langslice gui` opens a window of its own (on Windows through WebView2, which
Windows 11 includes). When it cannot, it opens a browser window, then a
browser tab, and as a last resort prints an address to open in a browser.
`langslice gui --no-window` only prints the address. The command keeps running
until the window has been closed for five seconds.

## The window shows tool calls but not the agent's words

The window reads the agent's messages from Claude Code's record of the
conversation. For Codex and Antigravity it shows the agent's tool calls and
the engines its scripts run, without its words.

## An agent did not register a brain

A brain on no agent (**Unassigned** in the Agents step) and images in
**Unsorted** are left out of the run. Give the brain to an agent and send the
project prompt again.

## “… is locked by another writer”

Another program is writing to the same job, such as a second agent on the
same brain. Wait for it to finish; run one registration per job at a time.

## “The job in this folder was made with other settings”

The folder already holds a job made another way, such as with another atlas.
Continue it as it was made, or ask your agent to start it over, which
discards its work.

## Windows: a path is too long

A registration fails with a message that names a path longer than 260
characters, or says a file in the job folder cannot be found or written.
Windows refuses such paths unless long paths are on, and a deformation's
files need them. In PowerShell,
`(Get-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem).LongPathsEnabled`
prints `1` when they are on. To turn them on, open PowerShell as
administrator, run
`Set-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem LongPathsEnabled 1`,
and restart your AI app.

## Windows: deformable fits do not use the NVIDIA GPU

In Miniforge Prompt, run `conda activate langslice`, then:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

`False` means this PyTorch uses the processor only. Install its CUDA build as
[Installation](getting-started/install.md#1-install-langslice) shows, with
`--force-reinstall` added.

## Something else

Open an issue at
[github.com/greenpolo/LangSlice/issues](https://github.com/greenpolo/LangSlice/issues)
with the LangSlice version (`langslice version`), your operating system and
AI app, what you did, and the full message.
