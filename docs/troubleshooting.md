# Troubleshooting

## Can it register a 3D volume?

Only 2D histological sections for now; 3D volumes may come later. That said,
if you asked an agent to use LangSlice to register a 3D volume, it could
probably figure it out.

## The terminal does not know `langslice`

Run `conda activate langslice` (on Windows, in Miniforge Prompt).

## The app cannot start LangSlice

In a new conversation, send **Set up LangSlice.**, then quit the app fully
and reopen it. In Claude Code, if the tools are still missing, run `/mcp`,
pick `plugin:langslice:langslice` and choose **Reconnect**.

## The first registration takes a long time to start

It is downloading the atlas (about 2 GB), once per atlas.

## The window does not open

Run `langslice gui --no-window` and open the address it prints.

## An agent skipped a brain

Brains in **Unassigned** and images in **Unsorted** are not registered.

## “… is locked by another writer”

Another agent is working on the same brain. Run one at a time.

## Windows: a path is too long

In PowerShell as administrator, run
`Set-ItemProperty HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem LongPathsEnabled 1`,
then restart your AI app.

## Windows: the GPU is not used

If `python -c "import torch; print(torch.cuda.is_available())"` prints
`False`, install [PyTorch's CUDA build](https://pytorch.org/get-started/locally/)
in the `langslice` environment.

## Something else

[Open an issue](https://github.com/greenpolo/LangSlice/issues) with
`langslice version`, your OS and AI app, and the full message.
