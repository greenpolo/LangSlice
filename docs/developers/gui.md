# The LangSlice window

The LangSlice window is where you set up an experiment's registration and
watch it run. A project holds the experiment's brains, each a list of image
files wherever they are, what the agents are asked and which agent
registers which brain; you hand it to your agent app (Claude Code, Codex or
Antigravity) with one line. While the agents work, the window shows each
brain's progress, the pictures the agent looks at, what it is doing, the
sections' current placements and the steps it can undo. It reads the
project file and the brains' job folders, so it works the same whether the
run is a coding agent, LangSlice's own agent or a script. Closing the window
does not stop the run.

## Opening it

```bash
langslice gui                          # the Projects page
langslice gui ~/data/exp12             # a project folder (it holds langslice-project.json), on its Start page
langslice gui ~/data/brain1            # an image folder (its langslice/ job folder) ...
langslice gui ~/data/brain1/langslice  # ... or the job folder itself, in the viewer
langslice linear run ~/data/brain1 --gui   # start a run and open the window on it
langslice gui ~/data/exp12 --tab viewer    # open on another tab: projects, start, viewer or settings
```

LangSlice serves the window from this computer only. It opens as
a desktop window of its own, titled LangSlice, with LangSlice's icon and its
own entry in the taskbar or dock; no browser is involved (on Windows it is
drawn by WebView2, which Windows 11 includes, through pywebview). When
pywebview cannot import it opens as
a browser window without an address bar, using Chrome, Chromium, Edge or
Brave; without one of those, as a tab in the default browser; if that fails
too it prints the address to open. `--no-window` only prints the address, and
`--port N` serves on a fixed port. The command keeps running until Ctrl-C, or
until the window has been closed for five seconds.

## What it shows

The top bar has three tabs, **Projects**, **Start** and **Watch**, and
**Settings** at its right. Start and Watch show the chosen project, whose
name stands beside the tabs. The window opens on the first project's Start
page, else on the first job's viewer, else on the Projects page. In the job
picker and its tooltips a path under your home folder is written from `~`.

## Projects

The Projects page lists the projects given on the command line and those
made or opened on this computer (`~/.langslice/recent_projects.jsonl`, one
line per project made or opened, by the window, `langslice project FOLDER
new` or your agent; `LANGSLICE_RECENT_PROJECTS` names another file, or
`off`), the most recently changed first. Each row has the project's name,
its folder, its brains, images and agents, and its state: **Setting up**
before any brain's registration began, **Running** while one runs,
**Finished** once every brain was submitted, else **Waiting**.

**New project** asks for a name and a location, chosen in the window's own
file browser, and makes the project in a folder of that name there (its
`langslice-project.json`, with `brains/` and `agents/` beside it).
**Open…** opens a folder that already holds a project. Clicking a row opens
the project on its Start page, or on Watch while it is running or once it
has finished.

## The Start page

The Start page is one scrolling page in five numbered steps. Every change is
saved to the project file as you make it: **Synced · your agent sees changes
here** at the top says so. When your agent changes the project, what it
changed (a brain and its new images, a setting, an agent) is highlighted for
a few seconds, and a brain it changed says **Updated by your agent**.

1. **Brains.** Choose **Add images**, then select files or folders. To open
   a folder by path, paste its path and press Enter or **Go**. **Review groups**
   shows the new image count for each brain before you save. Use **One brain
   per folder** for separate specimens, **Group by filename** for names like
   `A_s001` and `B_s001`, or **Add to one brain** to give the selection a
   new or existing brain name. LangSlice skips images already in the project
   and leaves the files in place. Each brain is a card
   of thumbnails in section order. Click to select an image, Shift-click for
   a range, Ctrl-click (Cmd on macOS) to add one; drag the selection to
   reorder it or onto another brain, or onto **Drop images here to start a
   new brain**. With images selected, **Move to…**, **Split brain here**
   (the selected image and those after it become a new brain) and **Remove
   from project** (the files stay where they are) act on them. A brain's
   name can be clicked to rename it; **Sort by name**, **Reverse** and
   **Merge into…** act on the whole brain. Under its thumbnails, a free-text
   box holds notes on that brain (its stain, damage, sections out of order,
   which hemisphere is marked, what its cell maps mark), given to its agent
   as written; grey example text shows the kind of thing to write.
   **Details** holds what may differ from the experiment for that brain:
   atlas, cutting plane, thickness, interval and pixel size. A field left
   empty shows in grey the value that applies: the experiment's, or for the
   pixel size the one the brain's image files record (the same tags the run
   reads; "0.65 (2 of 3 files)" when only some record it, a range when they
   differ, "Not in the files" when none does); a pixel size set per file
   reads "Per file (N files)", and a number typed there replaces it. Its
   **Cell maps** lists the files of the brain's segmented cells: **Add cell
   maps…** picks a folder of cell files (each named like its section) or one
   table (`.csv`, `.tsv`, `.parquet`), each a channel named after its file,
   with **Change…** and a remove button. They become the brain's job's cell
   maps ([settings](../reference/settings.md#cell-maps)); what they mark and
   their units go in the brain's notes.
2. **The experiment.** The atlas (every atlas BrainGlobe describes, grouped
   into mouse, rat and other, with its description), the cutting plane, and
   the section thickness, interval and pixel size for every brain (left
   empty, the pixel size shows in grey what the image files record, as a
   brain's does).
3. **What to do.** Positioning, rigid registration, deformable registration
   (the project's tasks). **Tell the agents** is a free-text box given to
   every agent as written. **Advanced** lists the engines; unticking one
   adds `Do not use <engine> in this project.` to that text, and ticking it
   again takes the line out.
4. **Agents.** How many agents register the brains side by side, each in
   its own session. Drag a brain onto the agent that should register it;
   each agent shows its brains and sections, and its model and effort
   (**as your session** unless you pick one). Brains on no agent are listed
   under **Not in this run**, with their section counts; dropping a brain
   there takes it off its agent. Nothing is shared out automatically.
5. **Hand it to your agent.** The one line to paste into your agent app,
   with **Copy**. What would keep the project from a run (a brain without
   images, a missing file, a name that cannot be a folder name) is listed
   above it.

## Watch

Watch shows the project's brains as a strip of cards above the agent
viewer. Each card has the brain's name, its agent, its state, its section
count and four bars, **Place**, **Align**, **Warp** and **Check**: how many
of its sections are placed, aligned, warped and looked at. While its agent
is at work, the card says what it is doing in plain words (**Warping
sections with FireANTs · 9 of 14**: an engine's or a search's candidates
done, and a command left in the background says so). A brain on no
agent says **Not in this run**. Clicking the card of a brain whose
registration has begun shows it in the viewer; **Following Agent N** at the left follows one agent, moving the
viewer to the brain it is working on, with what that agent is doing under
it. Before any brain's registration has begun, Watch says so.

## The agent viewer

The agent viewer has two views, chosen by **Simple | Extended** at the
viewer's own top right corner, under the top bar (or `v`); the window remembers the choice.

**Simple**, the view it starts in, shows three things: the agent at work,
the sections it is working on, and where they sit from front to back. The
agent has a margin of its own, a column left of the pictures: at its head
the LangSlice mark, the model's name and its state (Working while a tool
call runs, Thinking between calls, Done); under them the agent's latest
words in a room of fixed height, a summary of its reasoning in italic, a
message upright, coming in one word after another. Under the words, a quiet line for each
tool call the agent has been waiting on for more than 4 s (fits, plane
searches, making images; quick calls never show): the call in plain words,
what it works on, a clock and a hairline bar. When the job has run the same
tool before and it took at least 4 s, the bar fills towards its usual time
in this run (the median) and sweeps once the call runs longer; otherwise it
sweeps from the start. An engine's or a search's call that counts its
candidates fills the bar by them instead (`9 of 14`), and a command the
agent left in the background says so. At most two such lines show at once; more running
calls are counted under them (`and N more running`). A call still open after
6 hours belongs to a run that stopped without closing it, and is not shown.
Up to three sections are shown large with their name and position; more are
dealt out as a grid of small pictures, and the finished run shows every
section. A picture shows the section as its file holds it (no background is
taken away or toned), clear where the slide was not scanned, with the atlas
borders as a layer over it, drawn from the core's layers. The window takes
the slides' own glass for its ground (the median of the middle section's
edge) and turns light or dark to match it, as ABBA has a brightfield and a
darkfield mode. A new focus is shown once
its pictures are ready (at most 4 s); a section still shown glides to its
new place, a new one fades in and a section's new drawing crossfades over
the old one. Under the pictures is the cutting axis: a millimetre ruler
over the placed sections' span, and under it every placed section's
thumbnail in the order of its position, joined to its mark on the ruler; a
thumbnail glides when the agent moves its section. Pointing at one names its
section; clicking shows it. The wheel zooms, dragging pans and a
double-click shows the whole span. With **3D** on (the **2D | 3D** switch beside
**Simple | Extended**), the atlas brain in three dimensions takes the
cutting axis's place, as in Extended (below).

**Extended** answers three questions: what is the agent doing, what does
the registration look like, and how did it get here.

- **Job.** The job picker in the top bar lists the folders given on the
  command line and the jobs opened recently on this computer
  (`~/.langslice/recent_jobs.jsonl`; `LANGSLICE_RECENT_JOBS` names another
  file, or `off`), newest first. The window shows the most recently changed
  job until you pick one; the address then names it (`#job=<n>`).
- **What the agent is doing now.** The same margin as Simple, with the
  whole log (below) in the place of the latest words and the line of any
  slow call at its foot; over the pictures the progress meters: how many
  sections are placed in the atlas, aligned to it and warped to fit. A step
  the job did not ask for has no meter. A coding agent keeps its own words
  in its app, so for such a run the margin shows what the agent is doing in
  their place.
- **Pictures.** The sections the agent's latest call worked on (a change,
  `look` or `zoom`; before the first, every section), four to a page (the
  arrows). Each shows its section under its current registration with the
  atlas borders, drawn by the window from the job folder and drawn again
  whenever that section's registration changes, with its name, position,
  how it was aligned, whether it is warped and whether it is damaged.
  **Follow the agent** (on to start with; `f`) keeps the pictures on the
  agent's latest call. Looks and zooms the agent asks for in one turn run
  side by side (a look or zoom that starts while the previous one runs, or
  within a second of its end, joins them) and are shown together: their sections stay on the stage side
  by side, and each zoom stays pushed in until the last of them has pushed
  in too, then they let go together. Clicking a section on the cutting axis, a picture or
  a name in the journal shows it and stops following.
- **3D.** **2D | 3D** at the top right (in both views, remembered) swaps
  the cutting axis for the atlas brain in three dimensions: the sections in
  focus in a narrow column on the left, and filling the rest the atlas's own brain surface (its
  BrainGlobe root mesh, as brainrender draws it) with every placed section
  where its current linear placement puts it, as a slab carrying its
  picture, as thick as the job's sections (10 µm when the job does not say,
  marked *assumed*). A section the agent has not placed yet is not drawn.
  Before its in-plane alignment a section is its picture as the job keeps
  it, at its true pixel size, centred on the atlas at its position, so
  shrinkage, turns and offsets show as they are; it moves only when its
  registration changes, and the sections one call changes come in one after
  another. Each section is cut to its tissue by the server (the
  same cut as the 2D pictures', sent as the picture's alpha channel): the slide's flat ground and
  any smooth glare or grey smear touching it are left out, dim tissue is
  kept, and dirt on the slide apart from the tissue is dropped. The sections
  the agent is looking at lift a little, brighten a little and carry the
  accent colour along their edge (they are shown in 2D on the left), and the
  others grey a little; farther sections are a little darker;
  sections are never see-through. Between closely stacked sections the
  inside of the brain shows in the sections' own tissue colour. The brain
  keeps a thin outline so it reads around the sections. Drag to turn the brain, scroll to zoom; pointing at a section
  names it, clicking shows it. With reduced motion the sections move at
  once.
- **Where the sections sit in the brain.** The cutting axis, as in Simple,
  with the atlas template's pictures at regular steps above the ruler.
- **Review.** The button at the top right (or `r`) shows one section at a
  time, every section in order; the arrow keys flip through them and `Esc`
  ends the review. Drag a box around a part that looks wrong and type a few
  words under it; `Enter` keeps the comment in the job (`review.json`),
  `Esc` drops it. Each section shows its comments, a box with the words
  above it; once the section has changed since you wrote one, it is faded
  and says *revised*, and the section's new picture fades in over the old
  one while you watch. The `×` beside a comment removes it. The button counts
  the comments still open. Then tell your agent to look at the comments:
  while one is still open, **Copy the line for your agent** in the review's
  bar copies `Address my review comments in "<job folder>".` to paste. It
  reads them with `langslice job FOLDER review_comments`, which saves a
  picture of each commented section with its boxes, and briefs a
  registration agent on what to fix. Review works in both views.
- **The run so far.** The journal, in the margin: a timeline of the agent's
  own words, its messages and reasoning summaries, each at its minute of the
  run. The job statement asks every agent to write, before each step, one
  plain sentence saying what it is about to do and why. Between them, one
  quiet line per tool call, named in plain words, with its section or how
  many it worked on; open a line for the inputs; the tool's own name is
  beside its plain words. Calls of one tool in a row share one line (`×n`)
  that opens to show each. A line's pictures open large with their caption,
  the words the agent read with them. The journal follows its end until you
  scroll away from it.

The agent's words come from LangSlice's own agent trace when the job folder
holds one. For a run by Claude Code they come from Claude Code's transcript
of the session, read while it is written: LangSlice looks under
`~/.claude/projects` for the session (or subagent) whose `start_job` call
names the job's folder, and shows its messages and reasoning summaries from
that call on. It reads those files and writes nothing;
`LANGSLICE_CLAUDE_TRANSCRIPTS` names another folder, or `off`. Other apps'
runs show their tool calls only.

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
`total`.

The window is neutral around the pictures, with one accent colour for what
is happening now; it is light or dark as the slides' glass is (above). The agent's own words are set in a serif face, the
window's own in a sans-serif face.

The viewer changes nothing of the registration: it writes only the review
comments, to their own file, and the Export menu's files.

## Export

**Export** in the top bar writes the shown job's registration as a file for
another program, under the job's `exports/` folder:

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
- **ABBA project, linear only (.abba)**: the same project without the warp
  steps, for placing your own control points in ABBA.
- **QuickNII (.json)** and **VisuAlign (.json)**: `exports/quicknii.json`
  and `exports/visualign.json` with the section images they name, the files
  `submit` writes (both are written together).
- **DMC-BrainMap (folder)**: an animal folder DMC-BrainMap reads, each
  section with its registration.

The menu lists the formats of LangSlice's export registry
(`tools/bookkeeping/export_formats.py`, `GET exports`), so a format added
there appears in the menu.

While a file is written the menu says so; then it gives the file's path,
**Open folder** and **Copy path**, or why nothing was written. An ABBA
project needs the Allen mouse atlas, coronal sections and one pair of
cutting angles for the whole stack.

## Settings

Only you set these, in the window; no agent tool reads or changes them.
Three cards, in this order:

- **Connections.** How LangSlice reaches a model: your ChatGPT account (the
  **Sign in with ChatGPT** button opens the sign-in page in your browser), or
  an OpenAI, Claude (Anthropic) or Gemini API key pasted into its card. Each
  card says whether it is signed in, has a key saved, or has a key set in the
  environment. Click a card to choose it. Keys are saved on this
  computer in `~/.langslice/provider_credentials.json`, the sign-in in
  `~/.langslice/openai_auth.json` (`LANGSLICE_OPENAI_AUTH` names another
  file); a saved key is never shown again, and saving a new one replaces it.
  A key set in the environment (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
  `GEMINI_API_KEY` or `GOOGLE_API_KEY`) wins over a saved one. A Claude key in
  `~/.langslice/anthropic_api_key` counts as saved.
- **Agent model.** The model and reasoning effort for the chosen connection,
  starting at LangSlice's default where it has one (the ChatGPT account's
  `gpt-6.1-sol`, also offered for the OpenAI API key). The Claude and Gemini
  keys have no LangSlice default: choose a model. `langslice linear run`
  started without `--model` uses the chosen connection's saved model, and its
  saved effort unless `--reasoning` is given; with nothing saved it uses its
  own default model.

The choices are saved in `~/.langslice/settings.json`
([file formats](../reference/file_formats.md#settings-langslicesettingsjson)); `LANGSLICE_SETTINGS` names another file, or
`off` for none.

## How it works

The page is built from `src/langslice/gui/web/` (React, TypeScript,
Motion) by `npx vite build` into `static/index.html`, `ui.js` and `ui.css`,
which are committed, so installing LangSlice needs no Node.

The window is a page served by `langslice gui` on `127.0.0.1` under a random
address, reachable only from this computer. The agent viewer watches the job folder's files
(`logs/events.jsonl`, `views.jsonl`, `trace/`, `state.json`,
`job.json`; see
[file formats](../reference/file_formats.md)) four times a second while a page looks at the
job, and serves only the folders it lists. The sections' pictures, the cutting axis's
thumbnails, and the 3D view's sections (their thumbnails' corners,
`GET jobs/<n>/space`) and atlas brain (its BrainGlobe root mesh and its
cross-sections, `GET jobs/<n>/shell`), all in the 3D view's frame, are made by the window itself, with LangSlice's own picture code,
from the job's settings, images, state and saved deformations, without
opening the job: nothing is written to the folder. The pictures are kept in
memory and drawn again only when a section's registration changes.

The project pages read the project file whenever it changes and write it
only through `langslice.job.project`, the same functions `langslice
project` uses: each edit is applied to the file as it stands and written
against the revision it was read at, so an edit your agent made a moment
earlier is kept. An edit that would add a problem to the project is
refused. The choices (the atlases, the tasks) come from the installed
LangSlice. Thumbnails are drawn only of image files the project lists. The
viewer only reads; the project pages' edits, the Settings tab's changes,
the review comments (`review.json` in the job folder) and the Export menu
are the only requests that write (Export only under the job's `exports/`
folder and `registration.json`, never the job's state), and the window
accepts them only from its own page.
