# The LangSlice window

The LangSlice window writes the message that starts a registration in your
agent app, and shows the registration while it runs: the pictures the
agent looks at, what it is doing, the sections' current placements and the
steps it can undo. It reads the job folder, so it works the same whether the
run is LangSlice's own agent, a coding agent (Claude Code, Codex,
Antigravity) or a script. Closing the window does not stop the run.

## Opening it

```bash
langslice gui                       # the jobs opened recently on this computer
langslice gui ~/data/brain1         # an image folder (its langslice/ job folder) ...
langslice gui ~/data/brain1/langslice  # ... or the job folder itself
langslice linear run ~/data/brain1 --gui   # start a run and open the window on it
langslice gui ~/data/brain1 --tab prompt   # open on the prompt generator, filled in from the job
```

LangSlice serves the window from this computer only. With the `window` extra
installed (`pip install "langslice[window]"`, which adds pywebview) it opens as
a desktop window of its own, titled LangSlice, with LangSlice's icon and its
own entry in the taskbar or dock; no browser is involved (on Windows it is
drawn by WebView2, which Windows 11 includes). Without the extra it opens as
a browser window without an address bar, using Chrome, Chromium, Edge or
Brave; without one of those, as a tab in the default browser; if that fails
too it prints the address to open. `--no-window` only prints the address, and
`--port N` serves on a fixed port. The command keeps running until Ctrl-C, or
until the window has been closed for five seconds.

## What it shows

The window has three tabs: **Agent viewer**, **Prompt generator** and
**Settings** (top right). It opens on the agent viewer, or on the prompt
generator with `--tab prompt`. Opened without a folder and with no connection
chosen, it opens on Settings. In the job picker and its tooltips a path under
your home folder is written from `~`.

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
sweeps from the start. At most two such lines show at once; more running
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
  the comments still open. Then tell your agent to look at the comments: it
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

## The prompt generator

The prompt generator turns what you know about a brain into one message to
paste into your agent app (Claude Code, Codex or Antigravity, with LangSlice
installed). Only the folder of section images is needed; anything you leave
blank, the agent decides or asks you about.

- **Images.** The folder of section images. *How to copy a folder's path*
  says how on Windows, macOS and Linux; the quotes Windows' "Copy as path"
  adds are taken off.
- **Atlas** and **cutting plane.** Every atlas BrainGlobe describes, grouped
  into mouse, rat and other, starting on `allen_mouse_25um`, with
  BrainGlobe's own description beneath it; the plane is one of three
  buttons, and **Let the agent decide** leaves it to the agent.
- **Sections.** Thickness and interval in micrometres (whole numbers), and the
  pixel size, needed only when the image files do not record it.
- **Cell maps (optional).** One group per channel of segmented cells: its
  name, what it marks (`TH: dopamine neurons`), whether its coordinates are
  pixels of the section images, micrometres or pixels of another size (with
  that size), and its folder of files (each matched to the section image whose
  name it starts with) or its one table for the stack (`.csv`, `.tsv`,
  `.parquet`, with the column that names each row's section). Written as the
  job's `--cells` ([settings](../reference/settings.md#cell-maps)).
- **What to do.** Place along the atlas, align in the plane, warp to fit
  (the job's tasks; the first two are on to start with).
- **What you already know.** That the file names sort in cutting order; that
  the sections were cut straight (the cutting plane stays untilted); that
  every section is the right way up and unmirrored (no flips or quarter
  turns); and damaged sections, one per line as `file name: what is wrong`.
- **Notes for the agent.** Saved with the job; the registration agent reads
  them.
- **Where you'll use the results.** QUINT (PyNutil, QuickNII, VisuAlign),
  VERSO and DMC-BrainMap, none ticked to start with. Each one ticked is
  named in the message's request, for your agent: once the registration is
  checked, it prepares the files that program opens and tells you where
  they are. The command does not change, so the registration agent is never
  told. ABBA is not listed: a job reaches ABBA only by starting from ABBA.
  A job prepared in ABBA has no such card.
- **Advanced** (closed to start with): every tool the registration agent can
  use, grouped by task, each with a short description and its own name; all
  are on except `trace_borders`, `deepslice_place` and `brainways_ap`, which
  start off. Turning a tool off takes it away from the agent; turning on one
  that starts off adds it.
  The tools of a task you did not choose are greyed; so are the tools that
  something you said in *What you already know* leaves nothing to do. Some
  tools cannot be turned off. Below the warp's tools, **Image model**: the
  provider and model that draw a section's borders when the agent traces
  them (`--nonlinear-provider`, `--nonlinear-image-model`). It offers the
  providers a job accepts (your ChatGPT account, an OpenAI or Gemini API key,
  or none, which leaves the warp to fit each section to its stain alone) and
  the models LangSlice lists for each, says whether this computer has the
  provider's key or sign-in, and is greyed unless the run warps with border
  tracing on. Not set, the job uses LangSlice's default.

With `--tab prompt` and a folder, the form starts from that folder's job
(its `job.json`): its folder, atlas, plane, sizes, tasks, tools turned off,
what is kept on every section, damage notes, facts and notes.

The form is a column of numbered cards. The message beside it updates as
you type and is shown whole, and **Copy** puts it on the clipboard. It is a short request and the job's `langslice job FOLDER init`
command, holding only what you set:

````text
Please register my brain sections with LangSlice, following its register-brain skill: create the job with the init command below, then launch the registration and check the result. The command leaves out the pixel size (when the image files do not record it): choose it yourself, or ask me when the images do not tell you. When the registration is done, prepare the results for the QUINT tools (PyNutil, QuickNII, VisuAlign) and DMC-BrainMap. The command is quoted for bash; if your shell is another, quote it for yours.

```bash
langslice job /data/brain1 init \
  --tasks position,transform,nonlinear \
  --atlas allen_mouse_25um \
  --plane coronal \
  --position-thickness-um 40 \
  --position-interval-um 120 \
  --disabled zoom \
  --frozen '{"*":["orientation"]}' \
  --damaged '{"s012.tif":"left cortex torn"}' \
  --facts 'The file names sort in the order the sections were cut.' \
  --notes 'Injection in the right striatum.'
```
````

Each line of the command is one of `init`'s settings (`langslice job FOLDER schema
init` lists them all): `--tasks` what to do, `--disabled` the tools
turned off, `--enabled` the tools that start off and were turned on, `--frozen` what stays as it is on every section,
`--damaged` the damage notes, `--facts` the cutting order and `--notes` your
notes; `--nonlinear-provider` and `--nonlinear-image-model` appear only when
you choose an image model. A choice of tools the job would refuse (a task
with none of the tools that do it, a tool without the pictures it needs,
`look` with no kind of picture) shows in red instead of a message, with what
to turn back on. The command is written for bash; on Windows the agent
adjusts its quoting.

## From ABBA

A job prepared in ABBA (its `job.json` names ABBA as its host; see
[ABBA](../abba.md)) opens on the prompt generator with a **From ABBA** block
at the top:

- the snapshot folder, the atlas (and ABBA's name for it), the cutting plane
  and the snapshot pixel size, as fixed text. ABBA set them and the job holds
  them, so their fields below are greyed and the message leaves them out;
- **Keep the N sections' existing ABBA registrations (their positions may
  still move)**, ticked, when ABBA had registered some sections. Ticked, the
  message adds nothing and the job keeps them as ABBA prepared it; unticked,
  the command carries `--frozen '{}'`, which lets the agent redo their
  alignment and warps too. A box ticked under *What you already know* writes
  `--frozen` with the kept property on every section, and, while the
  registrations are kept, those sections' own entries beside it;
- each snapshot file with its ABBA slice name and whether ABBA had registered
  or warped it, so a damaged section can be named by its file.

Thickness and interval start from ABBA's slice spacing, when it had one;
check them.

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
- **Registration runs in.** *This app* (your agent app runs registration) or
  *LangSlice, using the connection above* (LangSlice's own agent runs it). It
  is greyed until the chosen connection is signed in or has a key, and then
  starts at LangSlice. The choice is saved in the settings file; nothing in
  LangSlice reads it: it changes neither your agent app nor
  `langslice linear run`.

The choices are saved in `~/.langslice/settings.json`
([file formats](../reference/file_formats.md#settings-langslicesettingsjson)); `LANGSLICE_SETTINGS` names another file, or
`off` for none.

## How it works

The page is built from `src/langslice/hosts/gui/web/` (React, TypeScript,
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
memory and drawn again only when a section's registration changes. The prompt generator's choices
(the tools, the tasks, the atlases) come from the installed LangSlice, so a
tool a newer version renames or removes is never offered, and its message is
made by LangSlice too (`POST generator/message`, which writes nothing): the
command is checked against the job settings `init` will build. The viewer and the
prompt generator only read; the Settings tab's changes, the review comments
(`review.json` in the job folder) and the Export menu are the only requests
that write (Export only under the job's `exports/` folder and
`registration.json`, never the job's state), and the window accepts them
only from its own page.
