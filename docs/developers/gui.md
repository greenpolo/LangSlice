# The LangSlice window

Use the LangSlice window to group section images by brain, choose an atlas
and assign brains to agents. A project stores the image paths, assignments
and instructions. Copy the project prompt into Claude Code, Codex or
Antigravity to start registration. The window and your agent share one picture:
the project file, and a file that records what you are looking at
([below](#what-your-agent-sees)).

The viewer reads each brain's job folder and shows current placements,
agent activity and progress. It also works for jobs run by scripts or
LangSlice's built-in agent. Closing the window leaves the run alone.

## Opening it

```bash
langslice gui                          # the Projects page
langslice gui ~/data/exp12             # a project folder (it holds langslice-project.json), on its Setup page
langslice gui ~/data/brain1            # an image folder (its langslice/ job folder) ...
langslice gui ~/data/brain1/langslice  # ... or the job folder itself, in the viewer
langslice linear run ~/data/brain1 --gui   # start a run and open the window on it
langslice gui ~/data/exp12 --tab review    # open on another tab: projects, start, viewer or review
```

LangSlice serves the window from this computer only. It opens as
a desktop window of its own, titled LangSlice, with LangSlice's icon and its
own entry in the taskbar or dock; no browser is involved (on Windows it is
drawn by WebView2, which Windows 11 includes, through pywebview). When
pywebview cannot import it opens as
a browser window without an address bar, using Chrome, Chromium, Edge or
Brave; without one of those, as a tab in the default browser; if that fails
too it prints the address to open. Folders and files are chosen in the operating
system's own dialogs: the window opens them through pywebview, and a page in a
browser asks the server, which opens them in a process of its own (tkinter; with no
display it says so). `--no-window` only prints the address, and
`--port N` serves on a fixed port. The command keeps running until Ctrl-C, or
until the window has been closed for five seconds.

## What it shows

**Projects** takes you back to the project list. Inside a project, switch
between **Setup** to edit the experiment, **Run** to monitor registration and
**Review & export** to check the registered brains and write them out.
**Recent jobs** on the Projects page opens the viewer independently of
a project. Paths under your home folder are shortened to `~`.

## Projects

The Projects page lists the projects given on the command line and those
made or opened on this computer (`~/.langslice/recent_projects.jsonl`, one
line per project made or opened, by the window, `langslice project FOLDER
new` or your agent; `LANGSLICE_RECENT_PROJECTS` names another file, or
`off`), the most recently changed first. Each row has the project's name,
its folder, its brains, images and agents, and its state: **Setting up**
before any brain's registration began, **Running** while one runs,
**Finished** once every brain was submitted, else **Waiting**.

With no project known the page shows only **New project**; otherwise it lists
the projects, with **New project** beside the search (name, folder or atlas).
Recent projects open in Setup until a brain starts, then in Run.

**New project** asks for a new folder, created in the experiment or image
folder and chosen in the system's folder dialog. That folder becomes the
project (its `langslice-project.json`, with `brains/` and `agents/` beside it).
The name starts as the folder's name and can be changed. A folder that is not
empty and holds no project is refused, with a message to make an empty one. A
folder that already holds a project is opened as it is, whether or not it is on
the list; that is how to open a project this computer has not seen.

## Setup

The sidebar shows image, unsorted image and assignment counts and links to
four sections.
Select the project name to rename it. Edits save to the project file.
Changes made by an agent are highlighted briefly.

1. **Brains & images.** **Add images** opens the system's dialog to select
   image files, slides or QuPath projects (several at once); **Add a folder**
   opens it to choose a folder, whose images are added. They go in **Unsorted**
   at the top, in no brain: LangSlice skips images already in the project and
   leaves the files in place, and no agent registers an unsorted image. Slides
   (`.czi`, `.nd2`, `.lif`, `.vsi`, `.svs`, `.ndpi`, OME-Zarr, multi-image
   OME-TIFF) and QuPath projects are converted first, in the background, into
   the project's `converted/` folder, each section its own OME-TIFF; a line
   under **Add images** says which file and section it is on and how far, then
   names any file left out and why, and the converted sections arrive in
   **Unsorted**. One add converts at a time. **Make brains…** sorts every unsorted image at once and shows
   the image count for each brain before you save: **One brain per folder** for
   separate specimens, **Group by filename** for names like `A_s001` and
   `B_s001`, or **Add to one brain** with a new or existing brain name.
   **New brain** adds an empty brain to drag images into, or to fill with
   **Add images** from inside it; it is saved once it holds an image.
   Each brain is one row: its name, its section count, what it sets for itself
   (an atlas, a plane, thickness, interval, pixel size, cell maps) and a strip of
   every section. Click a row to open it; one brain is open at a time, and its
   sections fill the space in order, numbered. Click to select an image,
   Shift-click for a range, Ctrl-click (Cmd on macOS) to add one, or drag a box
   from any empty place on the page; Ctrl or Cmd+A selects the open brain's
   images (or the unsorted ones), and Escape clears the selection. Double-click
   an image, or press Space with one selected, to see it larger with its path.
   Drag the selection to reorder it, onto another brain's row (hold it there to
   open that brain and drop it at a place), onto **Unsorted**, or onto **New
   brain**, which appears below the brains while you drag. Moving images to a
   place in another brain saves the move and the order in one edit.
   Right-click an image for **Preview**, **Move to** each brain or
   **Unsorted**, **New brain from** the selection and **Remove from project**
   (the files stay where they are); Delete removes the selection too.
   Drag a brain's row onto another to merge the two.
   Right-click a brain's row, or open its **⋯** menu, for **Add images…**,
   **Rename** (or double-click its name), **Brain settings**, **Sort by file
   name**, **Reverse order**, **Move images to Unsorted** and **Remove brain**,
   which asks whether its images go back to Unsorted or leave the project.
   Under an open brain's sections, a free-text box holds notes on
   that brain (its stain, damage, sections out of order, which hemisphere is
   marked, what its cell maps mark), given to its agent as written; grey
   example text shows the kind of thing to write.
   **Brain settings** holds what may differ from the experiment for that brain:
   atlas, cutting plane, thickness, interval and pixel size. A field left
   empty shows in grey the value that applies: the experiment's, or for the
   pixel size the one the brain's image files record (the same tags the run
   reads; "0.65 (2 of 3 files)" when only some record it, a range when they
   differ, "Not in the files" when none does); a pixel size set per file
   reads "Per file (N files)", and a number typed there replaces it. Its
   **Cell maps** lists the files of the brain's segmented cells: **Add a table…**
   picks one table (`.csv`, `.tsv`, `.parquet`) and **Add a folder…** a folder
   of cell files (each named like its section) in the system's dialog, each a
   channel named after its file, with **Change…** and a remove button. They become the brain's job's cell
   maps ([settings](../reference/settings.md#cell-maps)); what they mark and
   their units go in the brain's notes.
2. **Registration.** Choose the atlas, cutting plane, section thickness,
   interval and pixel size. These defaults apply to all brains unless a
   brain's **Brain settings** override them. Measurements must be positive. Press
   Escape to reset an invalid entry. Select the registration steps and write
   instructions for all agents. Under **Registration engines**, unchecking an
   engine adds `Do not use <engine> in this project.` to the instructions.
   Checking it again removes that line. **Position and angle search** (GPU
   search code for each section's position and cutting angles) starts
   unchecked: a new project's instructions start with its line
   (`langslice.job.project.SEARCH_OFF`), which asks the agent to place every
   position and angle by eye.
3. **Agents.** The agents are cards at the top, the unassigned brains
   below. Drag a brain onto an agent, or select one or more brains and use
   **Assign** on the destination agent. Each card shows its brain and section
   counts, model and effort; click the counts to list its brains, unassign
   one, or drag it to another agent or back to **Unassigned**, which leaves it
   out. **Add agent** creates another session. The default model and effort
   are the current session’s. Effort is a slider over the model's levels.
   **Estimated time** under it is how long the model usually takes at that
   effort for the agent's sections, with the project's other agents running
   at the same time; its tooltip gives the range 8 in 10 past runs fell in
   (`web/src/data/runTime.ts`, fitted on this lab's agent runs). Removing an agent leaves its brains
   unassigned. The models offered are those of the project's agent programs
   (Claude Code, Codex, Antigravity), which the main agent sets to its own;
   with none set, those of the programs found installed (`claude`, `codex`,
   `agy`). An installed Codex or Antigravity is asked for its models
   (`codex debug models`, `agy models`); otherwise the window offers the ones
   it knew at release. With no program set or found, the step asks which
   agent the user uses; **Models from** changes the choice.
   **Review each brain with fresh eyes**, below the cards and off in a new
   project, sets the project's `review`: once a brain is submitted, the main
   agent has a new agent critique it, the brain's agent fix the worst problem,
   and a second new agent judge each changed section before and after,
   unlabelled; the fix stays only where it wins, at most two rounds.
   Turned on, its model is Sonnet where the project's programs offer it
   (`forms/models.py` `REVIEW_MODEL`), else the session's; its model menu and
   effort slider are the agent cards'.
4. **Review run.** Check the atlas, steps and assignments, the brains no
   agent has and the unsorted images, which the run leaves out. **Copy prompt**
   copies the instruction to send in Claude Code, Codex or Antigravity.
   Sending it there starts registration. The window itself starts no jobs.
   When a job exists, **View run** opens its progress.

## What your agent sees

The window writes what you are looking at to `~/.langslice/window.json`
(`LANGSLICE_WINDOW` names another file, or `off`): when you last moved, the
page (`projects`, `setup`, `run`, `review` or `jobs`), the Setup step
(`images`, `registration`, `agents` or `launch`), the project's folder, the
shown job's folder, the brain and section open, the sections on screen, and
all of it as one sentence in `says`. It is rewritten shortly after you go
somewhere else and marked `open: false` when the window closes. Your agent
reads it with `langslice window`, and `langslice project FOLDER show` prints it
as `result.window` beside the project, so "this brain" and "here" mean
something to it. The agent can do everything the window does with `langslice
project`; the window starts no run, and imports none.

## Run

Until the first job appears, **Run** links to the setup step you need. Once a
job exists, **Run** is one stage that shows what the agent is working on, and
little else.

- **The stage** shows the sections the agent works on, drawn under their
  current registration and redrawn as it writes them: the sections its scripts
  write (a script's writes within 6 s of each other join, keeping the latest
  six), the ones an engine fits, the ones its tools name, and every section
  before it names any and once it has submitted. Between calls, the sections
  its words name. A set stays at least 2.4 s (a grid 4 s) before the next.
  The sections take the whole stage but the editor and the agent's words at
  its left: a row of sections beside either starts right of it, every other
  row spans the full width. The sections sit on one grid of columns, as large
  as rows laid out that way allow, filled in reading order so only the last
  row is short. The agent's words keep the height of a full bubble from their
  first line, so longer words do not move the sections.
- **The editor.** While the agent runs one of its own scripts, or writes or
  changes a file, a glass editor opens on the left with the code (a change as
  its removed and added lines), and the rows beside it move right. It is one
  of two widths: narrow when the code's longest line fits, else as wide as the
  bubble's column (at most about a third of the stage; longer lines wrap). It
  is never narrower than the scripts in the 45 s before it, and as tall as the
  code. A new script's code crossfades in the open editor. It closes 12 s after the script ends, so a run of scripts keeps it
  open. A script the agent moved on from while it runs
  (6 s after it began) leaves the editor for a pill.
- **The bubble** at the bottom left holds the agent's latest words and how
  long ago it said them. The atlas regions its words name are outlined in the
  sections on the stage (when six or fewer are shown), their words underlined
  in the bubble and their names listed under it; a section its words name has a
  ring. The line under the bubble says what the agent is doing: the
  script it runs and for how long, the pictures it is looking at, a tool's
  title, or *Submitted*. Under it, **What it looked at** opens the pictures the
  agent looked at last, as it saw them (what a LangSlice tool returned, what it
  drew and opened itself), laid out on the stage. A pill for each script,
  engine (a fit, a warp, a search) or background command still running behind
  the agent shows its name, its progress (*n of N*, or *n saved* for a script's
  writes) and its time.
- **The foot** has each brain's progress: **Placed**, **Aligned** and
  **Warped** count the sections that have reached each step the job asks for.
  An *initial* position comes from the job's starting spacing and doesn't count
  as placed. **Activity** opens the log as a sheet on the right.
- **Agents.** With two agents or more, a row of pills at the top names them;
  the stage follows the one chosen, else the first one working, and moves to
  the brain that agent is on. Without a project, the stage moves to the next
  listed job that runs once the shown one is submitted or fails.

The person can take the view. A section clicked opens deep-zoomable under its
current registration, with its atlas borders (`B`) and their opacity, the
region names under the pointer (`N`) and a fit (`0`); it is redrawn as the
agent writes it, and **Review** opens it in **Review & export**
([below](#review-and-export)). A picture clicked in that layout fills the
stage (scroll to zoom, drag to pan); a brain clicked in the foot shows all its
sections. **Return to agent view** or `Esc` gives the stage back. While the
view is taken, or after the person chose a brain, the stage doesn't move to
another brain until they return. The bubble is hidden while the view is taken.

The log lists messages, reasoning summaries, tool calls and pictures.
Expand a call to see its name and inputs. Repeated calls can share one
entry. Click a section name or choose from a call's section list to see
it. Open a picture to see its caption. Scroll back through earlier entries
without losing the current task. **Latest activity** resumes scrolling.

The agent's words come from LangSlice's own agent trace when the job folder
holds one. For a run by Claude Code they come from Claude Code's transcript
of the session, read while it is written: LangSlice looks under
`~/.claude/projects` for the session (or subagent) whose `start_job` call
names the job's folder, and shows its messages and reasoning summaries from
that call on, and the pictures its tool results carry. For a run by Codex they
come from Codex's session files (`$CODEX_HOME/sessions`, `~/.codex/sessions`,
and a `codex_home/sessions` folder in the job folder's parents up to four
levels): the session whose `start_job` call names the job's folder, its
messages, the pictures its calls returned, its commands and its file changes,
each kept with the brain the agent was working on (its last `start_job`, or a
call's `brain` argument). It reads those files and writes nothing;
`LANGSLICE_CLAUDE_TRANSCRIPTS` and `LANGSLICE_CODEX_SESSIONS` name another
folder, or `off`. Other apps' runs show their tool calls only. The window keeps
the newest 400 pictures of a job's agent in memory (`GET jobs/<n>/seen/<k>`).

Most of an agent's work happens in its own scripts, so the window reads two
more sources for what it is doing (`gui/watch/doing.py`). From the
transcript: each of the agent's own calls (a script it runs or writes, a
wait, a picture or file it opens), named by the one-line description the
agent gave a shell command, until its result comes (a background command's
when its notice comes); a picture it opens in the brain's folder brings that
picture's sections forward. From the brain's event log: the `work_start`,
`work_step` and `work_end` lines LangSlice's engines and stack searches write
from a script or a tool (an engine, its sections, how many candidates are
done, a search's candidate depths and angles). Both become calls of the
viewer's with an `activity` (`script`, `writing`, `waiting`, `looking`,
`reading`, `stopping`, `web`, `shell`, `fit`, `warp`, `search`) and a plain
title; an engine's progress comes as `progress` items with `done` and
`total`. A script that opens a job with `langslice.open_job` or `create_job`
writes a `script_start` line (its path, its process id and its source, up to
32,000 characters) and, when it exits, a `script_end` line (whether an
uncaught exception ended it); the window shows the script running from the
one to the other, and ends it sooner if its process is gone. Its writes
(`script_write`) count as its progress.

The window is neutral around the pictures, with one accent colour for what
is happening now; it is light or dark as the slides' glass is. The agent's own words are set in a serif face, the
window's own in a sans-serif face.

The viewer changes nothing of the registration: it writes only the review
comments, to their own file, and the exported files.

## Review and export

**Review & export** shows one brain's sections under their current
registration, one at a time, with the atlas borders over them. The left
column chooses the brain (the project's brains that have a job) and lists its
sections in stack order, each with its position and a badge counting its open
comments. Coming back from **Run**, which follows the agent, the tab returns to
the brain and section you left, with the borders and names as you set them.
Opened without a project, the tab shows the job open in the viewer.

The section zooms from the whole section down to its image file's own pixels.
Drag to pan; scroll, pinch or double-click to zoom (Shift+double-click zooms
out; with the picture focused, `+` and `-` zoom too). `←` and `→` (or `↑` and
`↓`) step through the sections, with Shift through the brains; a section opens
at the place you were zoomed into, so one place can be compared across
sections. **Borders** (`B`) shows or hides the atlas borders and the slider
sets their opacity; **Names** (`N`) names the atlas region under the pointer,
with the regions it lies in, and outlines it;
**Fit** (`0`) shows the whole section. The scale bar is in micrometres.

Shift+drag a box, or press **Comment** (`C`) and drag one, then type a comment.
`Enter` saves it in the job's `review.json`; `Esc` cancels the draft. After the
section's registration changes, earlier comments fade and are marked
*revised*. Use × to remove a comment. **Copy review prompt** copies
`Address my review comments in "<job folder>".` for your agent. The agent can
use `langslice job FOLDER review-comments` to see the annotated images.

The **Export** panel on the right writes the shown brain's registration as a
file for another program, under the job's `exports/` folder. It lists the
formats in two groups, **Adjust the registration by hand** (ABBA, QuickNII,
VisuAlign) and **Analyse** (QuPath, Fiji, napari, PyNutil, DMC-BrainMap,
region maps):

- **ABBA project (.abba)**: `exports/<image folder>.abba`, which ABBA 0.25
  opens with **File ‣ Load State** on its Allen CCFv3 atlas, started
  coronal. Each section opens from its own image file at its position and
  the stack's cutting angles, with its in-plane placement as an affine
  registration and its warp, when it has one, as a BigWarp landmark
  registration of up to 1,089 landmarks, about 2.5 µm from LangSlice's warp
  at the median: for viewing and analysis, too dense to edit by hand. Each
  warp takes 1 to 15 s to convert, one per processor core at once.
  `exports/abba_export.json` lists the sections left out and why, the
  landmark count, and how far each warp's landmarks are from LangSlice's
  deformation; the finished note gives the median.
- **QuickNII (.json)** and **VisuAlign (.json)**: `exports/quicknii.json`
  and `exports/visualign.json` with the section images they name, the files
  `submit` writes (both are written together).
- **QuPath project (.qpproj)**: each section's atlas regions as ABBA writes
  them for QuPath's ABBA extension (ROI set, transform and ontology), written
  back into the QuPath project the section came from, or into
  `exports/qupath/project.qpproj` ([QuPath](../qupath.md)).
- **Fiji ROI sets (.zip)**: `exports/fiji/<section>.zip`, each section's
  atlas regions as ImageJ ROIs on its own image file's pixels
  ([Fiji](../fiji.md)).
- **napari OME-Zarr (.ome.zarr)**: `exports/napari/<section>.ome.zarr`, each
  section's image with its atlas regions as a label image
  ([napari](../napari.md)).
- **PyNutil (visualign.json)**: the QuickNII and VisuAlign files again;
  PyNutil reads `exports/visualign.json` with the cell segmentations
  ([PyNutil](../quint.md#count-cells-with-pynutil)).
- **DMC-BrainMap (folder)**: an animal folder DMC-BrainMap reads, each
  section with its registration.
- **Region maps (.tif)**: each section's `labels.tif` and `coords.tif` in the
  job's `sections/<section>/` folder.
- **Run viewer (.zip)**: `exports/viewer/<job name>.zip`, every section's
  image at full resolution with its atlas borders, and the viewer page
  beside it as `exports/viewer/index.html`
  ([the viewer zip](../reference/file_formats.md#viewer-the-run-viewer-zip)).

The panel lists the formats of LangSlice's export registry
(`job/exports/formats.py`, those whose `group` is set, `GET exports`) under
the headings of `GROUPS`, each with its one-line description, so a format
added there appears in its group.

While a file is written the panel says so, with the seconds it has taken;
the QuPath, Fiji, napari and region-map exports, written section by section
(QuPath, Fiji and napari several at a time), show how many sections are done
of how many, on a bar. Then it gives the file's path,
**Open folder** (the folder the last export wrote) and **Copy path**, or why
nothing was written. An ABBA
project needs the Allen mouse atlas, coronal sections and one pair of
cutting angles for the whole stack.

## How it works

The page is built from `src/langslice/gui/web/` (React, TypeScript,
Motion) by `npx vite build` into `static/index.html`, `ui.js`, `ui.css` and
`ui-outlines.js` (the worker that reads Review's border rings), which are committed, so installing LangSlice needs no Node.

The window is a page served by `langslice gui` on `127.0.0.1` under a random
address, reachable only from this computer. The agent viewer watches the job folder's files
(`logs/events.jsonl`, `views.jsonl`, `state.json`,
`job.json`, and a coding agent's live transcript; see
[file formats](../reference/file_formats.md)) four times a second while a page looks at the
job, and serves only the folders it lists. The sections' pictures and their
thumbnails are made by the window itself, with LangSlice's own picture code,
from the job's settings, images, state and saved deformations, without
opening the job: nothing is written to the folder. The pictures are kept in
memory and drawn again only when a section's registration changes.

Review's pictures are tiles (`gui/pictures/tiles.py`, drawn by
`core/pictures/tiles.py`). `GET jobs/<n>/tiles/<section>` gives a section's
pyramid: its overlay's content at the overlay's 1,024-pixel scale, enlarged by
powers of two until a pixel is no larger than an image file pixel, cut into
512-pixel tiles at every level as OpenSeadragon counts them.
`GET jobs/<n>/tiles/<section>/<level>/<col>_<row>.jpg` is a tile's pixels.
Each tile is placed through the overlay's `Frame`,
deformation included: from the overlay itself while the tile is no finer than
it, from the section's working copy while that is fine enough, and beyond that
from the image file, a window at a time from the coarsest pyramid level of a
TIFF that is fine enough (another file type is decoded whole for each such
tile). `GET jobs/<n>/tiles/<section>/outlines` gives the atlas borders as
vector rings on the pyramid's full-size pixels (`gui/pictures/outlines.py`):
the atlas plane's region outlines, traced as every other LangSlice picture
traces them, at each of the run viewer's detail levels, with the regions they
name, in the run viewer zip's `borders.json` encoding. The page strokes them
at the screen's resolution, so they stay sharp at any zoom, and finds the
region under the pointer in them. The routes serve only the sections of the jobs the window lists,
and keep the most recent tiles in memory.

The project pages read the project file whenever it changes and write it
only through `langslice.job.project`, the same functions `langslice
project` uses: each edit is applied to the file as it stands and written
against the revision it was read at, so an edit your agent made a moment
earlier is kept. An edit that would add a problem to the project is
refused. The choices (the atlases, the tasks) come from the installed
LangSlice. Thumbnails are drawn only of image files the project lists. The
window lists no folder of its own: the dialogs that choose a folder, images or
a cell table are the system's, and the server reads only the folder you have
just chosen for a project, to say whether it is empty, a project or taken. The
viewer only reads; the project pages' edits,
the review comments (`review.json` in the job folder), the Export panel
and the view file are the only requests that write (Export only under the
job's `exports/` and `sections/` folders and `registration.json`, never the
job's state);
`dialogs/pick`, which opens the system's dialog for a page in a browser,
changes nothing. The window accepts them only from its own page.
