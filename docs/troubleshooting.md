# Troubleshooting

Your agent may reword these messages.

## The terminal does not know `langslice`

Run `conda activate langslice` (on Windows, in Miniforge Prompt). Once your
AI app has set LangSlice up, every new terminal knows `langslice`.

## The app cannot start LangSlice

It says LangSlice's server failed to start, has no LangSlice tools, asks
before every tool, or stops a tool after a minute. In a new conversation,
send **Set up LangSlice.**, then quit the app fully and reopen it.

## The first registration waits a long time before anything happens

LangSlice is downloading the atlas, once: about 2 GB for the Allen mouse
atlas at 25 µm, with its Nissl image.

## The LangSlice window does not open

`langslice gui` opens its own window (WebView2 on Windows, built into
Windows 11). Failing that, it opens a browser window, then a browser tab, and
last prints an address. `--no-window` only prints the address. The command
exits five seconds after the window closes.

## The window shows tool calls but not the agent's words

The agent's words come from Claude Code's record of the conversation. For
Codex and Antigravity the window shows only tool calls and engine runs.

## An agent did not register a brain

Brains in **Unassigned** and images in **Unsorted** are skipped. Assign the
brain and send the project prompt again.

## “… is locked by another writer”

Another program, such as a second agent on the same brain, is writing to this
job. Wait for it to finish; run one registration per job at a time.

## “The job in this folder was made with other settings”

The folder holds a job made another way, such as with another atlas.
Continue it as it was, or ask your agent to start over, which discards it.

## Windows: a path is too long

A registration fails naming a path over 260 characters, or a job file that
cannot be found or written. Deformations need long paths. In PowerShell,
`(Get-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem).LongPathsEnabled`
prints `1` when they are on. To turn them on, run
`Set-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem LongPathsEnabled 1`
in PowerShell as administrator, then restart your AI app.

## Windows: deformable fits do not use the NVIDIA GPU

In Miniforge Prompt, run `conda activate langslice`, then:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

`False` means PyTorch is CPU-only. Install the CUDA build as in
[Installation](getting-started/install.md#1-install-langslice).

## Something else

[Open an issue](https://github.com/greenpolo/LangSlice/issues) with
`langslice version`, your operating system and AI app, what you did, and the
full message.
