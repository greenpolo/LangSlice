---
name: register-brain
description: Set up and run a LangSlice registration of one brain (a folder of histology section images to a BrainGlobe atlas): create the job with the user's choices, hand it to a registration subagent, then check and export the results. Use when the user asks to register, align or place brain sections in an atlas.
---

# Register a brain with LangSlice

You (the main session) prepare the job, launch a registration subagent, check
what it produced, and handle import and export with other software. The
registration itself (positions, transforms, fits) happens in the subagent,
one brain per subagent, so its whole run is recorded in the job's trace and
every write is one undo step there; changes the user asks for go through
another subagent run on the same job.

## 1. The user's choices

If the user's message holds a `langslice job FOLDER init` command from the
LangSlice window's prompt generator, those settings are the user's choices:
run that command as given (change only its quoting to suit your shell, and add
any setting it names as left to you), and ask only about what its request says
it leaves out, and which subagent to use.

What `init` needs from the user, when the message and the files do not say:

- The folder of section images.
- The section pixel size in um, when the files do not carry it
  (`--pixel-size-um`).

Everything else has a default or is optional; ask only where the user's
message leaves a real choice open, and use what they mention:

- Tasks: Positioning (order and position along the atlas), Linear (in-plane
  alignment), Nonlinear (a deformation per section). `init` without `--tasks`
  runs all three.
- Atlas (default `allen_mouse_25um`) and cutting plane (coronal, sagittal,
  horizontal).
- Section thickness and interval (`--position-thickness-um`,
  `--position-interval-um`).
- An existing registration to start from (QuickNII or VisuAlign JSON/XML,
  DeepSlice CSV/JSON/XML, or a LangSlice `registration.json`): `--registration
  FILE`. With it and no `--tasks`, the placement is kept and only the
  nonlinear step runs.
- Cell maps, if the user has segmented cells per section: `--cells` (each
  channel's name, what it marks, and its tables or label masks; `langslice job
  FOLDER schema init` gives the form).
- Notes about the brain (a tear, a damaged section): `--notes`.
- How the agent works: code mode, the default (LangSlice's tools and scripts
  of its own), or tool mode, LangSlice's tools alone (`--agent-mode tools`),
  for a user who wants no code run or a fixed set of steps. The mode decides
  the subagent (step 3).

`init` takes the job flags `langslice job FOLDER schema init` lists (each with its
help, default and choices), among them `--notes TEXT` (the user's notes,
saved in the job). Check that `langslice job`
runs (`langslice job FOLDER schema init`); if it does not, follow the `setup` skill and
stop.

## 2. Create the job

```bash
langslice job FOLDER init --atlas allen_mouse_25um \
  --pixel-size-um 4.0
```

It prints one JSON object (`ok`, `result`, `artifacts` with the job's `card`
and `state`, `warnings`). Report any warning to the user (for example what a
`--registration` file did not place). A job already in the folder is
continued; changed inputs, and other job settings, are refused with `STALE_INPUT`,
whose message names `--no-resume`: ask the user
before starting over.

## 3. Launch exactly one registration subagent

Launch the subagent that `launch` names (`result.role`), the one the job's agent mode allows:

| Subagent | Can do | Use when |
| --- | --- | --- |
| `register` | the LangSlice MCP tools (`call_mcp_tool` on the plugin's `langslice_mcp` server) and view_file, which opens the pictures Antigravity saves from their replies: no shell, no file writes | the job is in tool mode (`init --agent-mode tools`): `launch` gives `role` `register` |
| `register-scripting` | the same MCP tools, plus run_command, write_to_file, replace_file_content and the web for scripts of its own with the LangSlice Python library (a starting transform it computes, an image it cleans, a method no tool has), and packages installed in the job's own environment | the job is in code mode, the default: `launch` gives `role` `register-scripting` |

Use `invoke_subagent` with `TypeName` set to that agent's name and
`Workspace` set to `inherit`. Make its prompt with `langslice job FOLDER launch` and pass `result.prompt` as the
prompt, unchanged, at its start. After it, on a run that follows up the user's
requests, add your own brief of what to change. Notes about the brain itself
belong in `init --notes` (the prompt holds them). Run `launch` again for each
launch: it reflects the job as it stands. Do not give the subagent any other
task. Run one subagent per job at a time. `langslice job` is yours, not the
subagent's: it sets the job up and checks it (`init`, `launch`, `status`,
`export_maps`) and runs no registration tool.

The model is the user's choice: the agents inherit this session's. Without a
chat, either agent runs headless, started in the job folder:
`agy -p "<result.prompt of launch>" --agent <result.role> --model MODEL --effort LEVEL --output-format stream-json`.

When the session ends, the plugin copies its transcript into
`FOLDER/trace/`.

## 4. Check the result yourself

When the subagent returns, do not trust its summary alone:

- `langslice job FOLDER status`: the job's state, tasks and open items;
  confirm the job was submitted.
- `FOLDER/registration.json` (derived from `state.json`, the truth) and the
  exports under `FOLDER/exports/` (`quicknii.json`, `visualign.json`) hold
  the numbers, for when a picture raises a question or the user wants detail.
  Submit writes no per-section maps: `langslice job FOLDER export_maps`
  writes them when they are wanted. `docs/reference/file_formats.md` in the
  LangSlice repository describes every file.
- Look at the pictures the job saved (`views/`, paths in `artifacts`) with
  view_file, and tell the user in plain words what looks right and what does not.
  If a picture and a number disagree, say so.
- Changes the user asks for go through another subagent run on the same job
  (step 3), with your brief of what to change after the launch prompt.

## 5. Import and export with other software

Starting from another program's registration is `init --registration FILE`
(step 1).

When the user's message names software they will use the results in,
prepare the results for it once the job is submitted and you have checked
it (step 4), then tell the user which files to open and where they are. An
export writes the job as it stands: after a correction, export again. The
job folder is `langslice/` inside the image folder unless `init --job-dir`
put it elsewhere.

- **QUINT tools (PyNutil, QuickNII, VisuAlign) and VERSO.** Run
  `langslice job FOLDER export_maps`. When the job has cell maps, it also
  writes `sections/<name>/cells_ccf.csv` (every cell with its atlas
  coordinates and region, and `fitted_on`); tell the user that counts of a
  channel a fit read (`circular` in the reply) are not independent. In the job folder's `exports/` it
  writes `visualign.json` (the placement and the warps: give this one to
  PyNutil, VisuAlign and VERSO), `quicknii.json` (the placement only, for
  QuickNII) and a PNG copy of each section beside them
  (`<stem>_sNNN.png`). Keep these files together: the JSON files name the
  PNGs. QuickNII and VisuAlign run on Windows and macOS only; PyNutil and
  VERSO run anywhere.
- **DMC-BrainMap.** The export is in LangSlice's Python library. Save this
  script as `scripts/export_dmc.py` in the job folder:

  ```python
  import sys

  import langslice

  print(langslice.open_job(sys.argv[1]).export_dmc_brainmap())
  ```

  and run it with LangSlice's own Python:
  `langslice job FOLDER python scripts/export_dmc.py FOLDER` (the job's
  `env/`, made on first use, imports LangSlice). It writes the animal
  folder `exports/dmc_brainmap/<animal>/` in the job folder, named after
  the image folder, and prints what it wrote. DMC-BrainMap holds the linear
  placement only: when `warps_left_out` names sections, tell the user that
  their warps are left out of this export and that PyNutil on
  `exports/visualign.json` keeps them.
- **ABBA.** Write the job as an ABBA project. Save this script as
  `scripts/export_abba.py` in the job folder:

  ```python
  import sys

  import langslice

  if __name__ == "__main__":
      print(langslice.open_job(sys.argv[1]).export_abba())
  ```

  and run it with `langslice job FOLDER python scripts/export_abba.py
  FOLDER`. It writes `exports/<image folder>.abba`, which ABBA opens with
  **File ‣ Load State** on the Allen Brain Adult Mouse Brain CCF 2017 atlas,
  coronal; `exports/abba_export.json` names any section left out and why.
  The user can also choose **Export ‣ ABBA project (.abba)** in the
  LangSlice window. Never import `quicknii.json` into ABBA: ABBA misreads
  its image sizes and cutting angles, and the sections land millimetres off
  and out of order. To start a job from an ABBA registration, export it from
  ABBA (QuickNII dataset, or the registration file) and pass it to `init
  --registration FILE` (step 1).

The LangSlice documentation (https://langslice.readthedocs.io) has a page
for each: QUINT, VERSO, DMC-BrainMap and ABBA. Point the user to the one
they need.
