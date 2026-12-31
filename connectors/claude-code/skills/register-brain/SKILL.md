---
name: register-brain
description: Set up and run a LangSlice registration of the brains in a LangSlice project (folders of histology section images to a BrainGlobe atlas): read or build the project, launch one registration subagent per agent of the project with its brains, then check and export the results. Use when the user asks to register, align or place brain sections in an atlas, points to a LangSlice project, or mentions the LangSlice window or workspace ("do you see the LangSlice workspace?", "what I have open").
---

# Register brains with LangSlice

You (the main session) read or build the user's project, launch the
registration subagents, check what they produced, and handle import and export
with other software. The registration itself (positions, transforms, fits)
happens in the subagents, so each brain's work is recorded in its own folder;
changes the user asks for go through another subagent run.

The LangSlice window (`langslice gui`) and you share one picture: the project
file, and `~/.langslice/window.json`, where the window records what the user is
looking at (its page and step, the project, the brain and section open, the
sections on screen). Read it with `langslice window`, or in `result.window` of
`langslice project FOLDER show`: it tells you what "this brain" or "here" means.
You can do everything the window does with `langslice project`; the window
starts no run, so launching is yours (step 2).

## 1. The project

A project is a folder the user chose for one experiment. Its
`langslice-project.json` lists the brains (each one's image files, wherever
they are; nothing is copied), the agents and the brains each one registers,
and what the agents are asked: the steps (`tasks`: `position` places,
`transform` aligns, `nonlinear` warps) and the user's own instructions. Each
brain's registration is kept in `brains/<brain>/`, each agent's scripts and
files in `agents/<agent>/`. The user edits the project in the LangSlice window
(`langslice gui`); you edit the same file with `langslice project FOLDER
COMMAND`, and the window shows your change as you make it. Every command prints
the project as it now stands, with `problems` (what keeps it from a run),
`unassigned` (brains no agent has) and `pixel_size_unknown` (each brain's
files that give no pixel size). The project's `unsorted` images are ones the
user added in the window but put in no brain; no agent registers them.

Set the project up yourself. The user talks about their experiment in their own
words and may not know you can do this: they need not learn LangSlice's
commands, files or terms (job folders, tasks, agents' prompts). The one
command they run is `langslice gui`, the LangSlice window: when it is not open
(`langslice window` says), ask them to open it, so they watch the project fill
in as you set it up and review it there. Do every step you can, then ask what
is left in one plain message, then tell them what you set and where in the
window to look.

- The user's message names a project ("Read my LangSlice project at ..."):
  run `langslice project FOLDER show` and work from it.
- The user talks about an experiment, or names images or folders of images,
  and no project: find the images (look in the folders they name or
  describe; ask where they are only when you cannot find them), make the
  project in the experiment's own folder unless they name another (`new`),
  `set 'programs=["claude-code"]'` (the window then offers this program's models
  for each agent), `add` the images or folders (without `--brain` they
  are grouped into proposed brains by the name before the section number,
  else by folder). Slide files that hold several sections (`.czi`, `.nd2`,
  `.lif`, `.vsi`, `.svs`, `.ndpi`, OME-Zarr, multi-image OME-TIFF) and QuPath
  projects (a folder with `project.qpproj`) are added the same way: `add`
  converts each section into its own OME-TIFF in the project's `converted/`
  folder first (about half a minute per large scan; the first `.vsi` downloads
  Java and Bio-Formats once), uses the pixel size set in QuPath for a QuPath
  image, and names each file it left out in `warnings`. Never convert slides
  yourself. Check that each proposed brain is one animal: `move`
  and `rename` until the brains carry the names the user uses. Tell them the
  brains are on the window's Brains & images step, where they can drag images
  between brains.

Fill what the project still lacks from what you can read first: the user's
messages, the files' tags and sizes, files beside the images (a metadata
sheet, a microscope's export, a dataset's description) and, for public data,
its source's records. Ask, in one message, only what that does not answer:

1. **Section thickness**, in um (`set thickness_um=N`).
2. **Section interval**: the distance from one section to the next, in um, or
   which sections of the series were imaged, such as every sixth
   (`set interval_um=N`).
3. **The experiment**: species and strain (the atlas: `set atlas=NAME`), the stain
   or label (`set --brain NAME stain=TEXT`), the regions the study cares about,
   whether the sections carry a hemisphere marking, and anything wrong with a
   brain (a tear, lost tissue, sections out of order: `set --brain NAME
   notes=TEXT`), and its cell maps if a segmentation found its cells
   (`set --brain NAME cells=JSON`, a list of channels like the job's
   `inputs.cells`; the window adds a cell map as its file alone, so what the
   brain's notes say about it, such as what it marks or its units, goes into
   its channel). What applies to the whole experiment goes into
   `set instructions=TEXT`, the user's text to the agents.
4. **Full or partial registration**: all three steps (the default), or only
   some (`set 'tasks=["position", "transform"]'`), or an existing registration kept for a brain
   (`set --brain NAME registration=FILE`: the QuickNII, VisuAlign or
   DeepSlice JSON).

5. **Pixel size**, the micrometres per pixel of the scans, for every file in
   `pixel_size_unknown` (`set pixel_size_um=N`; per file with `--brain`, JSON
   `{file name: um}`, when a brain's files differ). Files whose tags give it
   are not listed; PNG and JPEG files never give it. An image saved smaller than the scan has the
   scan's size times the shrink: say the number you will set and how you got
   it. Launch nothing while a file is listed.

A brain that differs from the rest (another thickness, atlas or cutting plane)
takes `set --brain NAME` with that setting.

**Agents.** The user gives each agent its brains, in the window or by telling
you (`assign BRAIN --agent NAME [--model M] [--effort E]`). A brain no agent has
is left out of the run. When no agent has a brain yet, propose an assignment to
the user (brains with many sections, or that are hard, are better spread over
agents) and assign it once they agree.

Check that `langslice project` runs; if it does not, or LangSlice's MCP tools are
missing, follow the `langslice:setup` skill and stop.

## 2. Launch the agents

Run `langslice project FOLDER launch`. It makes or continues each brain's job,
writes one prompt per agent into `agents/<agent>/logs/launches/`, and prints
each agent under `result.agents`: its `brains`, `model`, `effort`, `role` and
`prompt`. A refusal says what to fix (`problems`).

Launch one `langslice:register` subagent per agent (`role` `register`). It has LangSlice's MCP tools, plus Bash + Read + Write + Edit for scripts of its own with the LangSlice Python library (a starting transform it computes, an image it cleans, a method no tool has). Use the Agent tool with that `subagent_type`, and the agent's `model` and `effort` when it names them (otherwise it inherits this session's); send every agent's Agent call in one message so they run side by side.

Launch every agent of `result.agents` at once: one MCP server holds all the
brains, and each agent names the brain each tool acts on. Pass each agent's
`prompt` unchanged at the start of its subagent's prompt. After it, on a run
that follows up the user's requests or review comments, add your own brief of
what to change (step 3). Run `launch` again for each launch: it reflects the
brains as they stand. Do not give a subagent any other task, and run one
subagent per brain at a time.

LangSlice's MCP tools are the subagents'. `langslice project` and `langslice
job` are yours: they set the project up, launch it and run the fresh-eyes
review, and run no registration tool (`put-back`, step 3, only puts sections
back as they were). To read a brain, run one line of Python with its job's
environment: `langslice job BRAIN_FOLDER python -c "import langslice;
print(langslice.open_job(r'BRAIN_FOLDER').status())"`; `.review_comments()` and
`.export_maps()` are called the same way.

When a subagent finishes, the plugin copies its transcript into the `trace/` folder of each brain it opened.

Shell restriction: a plugin subagent cannot limit Bash to one command. If the user wants `langslice:register` to run only LangSlice's own Python, tell them to add the permission rules from the plugin README to their settings before launching.

Advisor: if you have an advisor tool, the subagents get it too, and nothing in the plugin can remove it, so a second model can shape the registration. Tell the user; if they want the subagents alone, `CLAUDE_CODE_DISABLE_ADVISOR_TOOL=1` (plugin README) and a restart of Claude Code turn it off.

## 3. Check the result yourself

When a subagent returns, do not trust its summary alone. For each of its brains
(the folder `brains/<brain>/` in the project):

- The job's `status()` (step 2's line of Python): the brain's sections, positions,
  transforms and deformations. `BRAIN_FOLDER/stack.json` has `"submitted": true` once it was submitted.
- `BRAIN_FOLDER/registration.json` (derived from `stack.json` and each section's `section.json`, the truth, and
  written at submit) and the exports under `BRAIN_FOLDER/exports/` (`quicknii.json`, `visualign.json`) hold
  the numbers, for when a picture raises a question or the user wants detail.
  Submit writes no per-section maps: the job's `export_maps()` writes them when
  they are wanted. `docs/reference/file_formats.md` in the
  LangSlice repository describes every file.
- Look at the pictures the brain saved (`views/`) with Read,
  and tell the user in plain words what looks right and what does not. If a
  picture and a number disagree, say so.
- Check that the subagent kept to what was asked. Nothing in LangSlice refuses
  a write for a step left out of `tasks` or for the user's instructions: they
  reach the subagent as sentences, and you hold it to them. A kept position or
  transform that changed shows in `status()`: compare it with what the user
  supplied (`BRAIN_FOLDER/job.json`'s `spec.inputs`); a position a write set
  reads `position_source: "written"`. If one changed, tell the user and
  relaunch with a brief to put it back.
- Changes the user asks for go through another subagent run on the brain's
  agent (step 2), with your brief of what to change after the launch prompt.
- Comments the user left in the LangSlice window (its Review: a box drawn on
  a section and a few words on what is wrong there) are kept in each brain
  folder's `review.json`. When the user asks you to look at them or fix them,
  print the job's `review_comments()`: it lists each comment (its section,
  words, box and whether it is still `open` or already `revised`) and saves a
  picture of each commented section with its boxes outlined and numbered (each
  entry of `pictures` has its file's `path`). Look at those pictures and judge what each
  comment asks for. Then launch that brain's agent as in step 2, with the
  `launch` prompt first and, after it, your own brief of what to fix, in your
  own words. When the subagent returns, print `review_comments()` again: a comment
  whose section changed is `revised`.
- Once a brain is submitted and checked, its fresh-eyes review (below) is
  done and `review_comments()` lists no `open` comment, delete its `BRAIN_FOLDER/scratch/` folder without asking: the
  subagent's own intermediate files (saved arrays, trial fits), often several
  GB, which nothing reads after the run. Do it again after each later run on
  that brain. Keep `scripts/`: they are how the work can be read and rerun.

**Fresh-eyes review.** When `launch` prints `result.review`, the user asked
for it: give each brain at most `review.rounds` rounds of this once the brain
is submitted and you have checked it yourself. Every reviewer is a fresh one,
and none of them changes the brain.

1. Launch one `langslice:review` subagent with the Agent tool, the review's `model` and `effort` when it names them (otherwise it inherits this session's), with `review.critique[BRAIN]` as its whole prompt,
   unchanged. It answers with the brain's problems, worst first. If it names
   none worth fixing, the review of that brain ends here.
2. Run `langslice job BRAIN_FOLDER snapshot`, then launch the brain's agent
   as in step 2, with your brief after its prompt: fix only the worst problem
   the reviewer named, on the sections it named (give its words), and submit
   again.
3. Run `langslice job BRAIN_FOLDER compare SNAPSHOT` (`result.snapshot` of
   step 2). It draws each section the fix changed twice, as it stands and as
   the snapshot held it, as A and B in an order it chose at random, and prints
   `result.judge`. Launch another fresh reviewer the same way with
   `result.judge` as its whole prompt, unchanged. `result.key` says which
   letter is the fix: keep it to yourself.
4. A section stays as the fix left it only where the judge picked the fix's
   letter. Put every other changed section back:
   `langslice job BRAIN_FOLDER put-back SNAPSHOT SECTION ...`.

Then start the next round from step 1, or stop at `review.rounds`. Tell the
user, per brain, what each round's reviewer found, what the fix changed, and
which sections kept it and which went back.

## 4. Import and export with other software

Starting a brain from another program's registration is `set --brain NAME
registration=FILE` (step 1).

When the project's `exports` (`quint`, `dmc-brainmap`, `abba`, `qupath`, `fiji`, `napari`, set with
`set 'exports=[...]'`) or the user's message name software
they will use the results in, prepare the results for it once a brain is
submitted and you have checked it (step 3), without asking again, then tell
the user which files to open and where they are. An
export writes the brain as it stands: after a correction, export again.

- **QUINT tools (PyNutil, QuickNII, VisuAlign) and VERSO.** Run the job's
  `export_maps()`. When the brain has cell maps, it
  also writes `sections/<name>/cells_ccf.csv` (every cell with its atlas
  coordinates and region, and `fitted_on`); tell the user that counts of a
  channel a fit read (`circular` in the reply) are not independent. In the
  brain folder's `exports/` it writes `visualign.json` (the placement and the
  warps: give this one to PyNutil, VisuAlign and VERSO), `quicknii.json` (the
  placement only, for QuickNII) and a PNG copy of each section beside them
  (`<stem>_sNNN.png`). Keep these files together: the JSON files name the
  PNGs. QuickNII and VisuAlign run on Windows and macOS only; PyNutil and
  VERSO run anywhere.
- **DMC-BrainMap.** The export is in LangSlice's Python library. Save this
  script as `scripts/export_dmc.py` in the brain folder:

  ```python
  import sys

  import langslice

  print(langslice.open_job(sys.argv[1]).export("dmc_brainmap"))
  ```

  and run it with LangSlice's own Python:
  `langslice job BRAIN_FOLDER python scripts/export_dmc.py BRAIN_FOLDER`. It
  writes the animal folder `exports/dmc_brainmap/<animal>/` in the brain
  folder and prints what it wrote. DMC-BrainMap holds the linear placement
  only: when its `facts` name sections under `warps_left_out`, tell the user that their warps
  are left out of this export and that PyNutil on `exports/visualign.json`
  keeps them.
- **ABBA.** Write the brain as an ABBA project. Save this script as
  `scripts/export_abba.py` in the brain folder:

  ```python
  import sys

  import langslice

  print(langslice.open_job(sys.argv[1]).export("abba"))
  ```

  and run it with `langslice job BRAIN_FOLDER python scripts/export_abba.py
  BRAIN_FOLDER`. It writes `exports/<brain>.abba`, which ABBA opens with
  **File ‣ Load State** on the Allen Brain Adult Mouse Brain CCF 2017 atlas,
  coronal; the printed result names any section left out and why
  (`skipped`).
  The user can also choose **Export ‣ ABBA project (.abba)** in the
  LangSlice window. Never import `quicknii.json` into ABBA: ABBA misreads
  its image sizes and cutting angles, and the sections land millimetres off
  and out of order. To start a brain from an ABBA registration, export it from
  ABBA (QuickNII dataset, or the registration file) and give it to `set
  --brain NAME registration=FILE` (step 1).

- **QuPath.** Write each section's atlas regions into a QuPath project as
  ABBA does, for QuPath's ABBA extension.
  Save this script as `scripts/export_qupath.py` in the brain folder:

  ```python
  import sys

  import langslice

  print(langslice.open_job(sys.argv[1]).export("qupath"))
  ```

  and run it with `langslice job BRAIN_FOLDER python scripts/export_qupath.py
  BRAIN_FOLDER`. Sections that came from a QuPath project go back into that
  project; the others into `exports/qupath/project.qpproj` in the brain
  folder (`path` and `facts["projects"]` name them). Tell the user to
  install QuPath's ABBA extension (BIOP catalog), open the project and an
  image, and choose **Extensions ‣ ABBA ‣ Load Atlas Annotations into Open
  Image** with **Split Left and Right Regions**, the atlas `facts["atlas"]`
  and `acronym`; BraiAn then counts cells in those regions.

- **Fiji and napari.** The same script with `export("fiji")` writes each
  section's atlas regions as an ImageJ ROI set, `exports/fiji/<name>.zip`
  (`facts["images"]` gives each set's image file): tell the user to open the
  image in Fiji and drag the `.zip` onto Fiji. With `export("napari")` it
  writes `exports/napari/<name>.ome.zarr`, each section's image with its
  atlas regions as a label image: tell the user to install the
  napari-ome-zarr plugin, drag the folder onto napari and show the
  `regions` layer.

The LangSlice documentation (https://langslice.readthedocs.io) has a page
for each: QUINT, VERSO, DMC-BrainMap, ABBA, QuPath, Fiji and napari. Point the user to the one
they need.
