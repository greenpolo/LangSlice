# The LangSlice window

How the window works, for a developer changing it. What a person sees and does
in it is in [the tutorial](../register.md); the window's rules are in
`src/langslice/gui/AGENTS.md`.

## Opening it

```bash
langslice gui                          # the Projects page
langslice gui ~/data/exp12             # a project folder (it holds langslice-project.json), on its Setup page
langslice gui ~/data/brain1            # an image folder (its langslice/ job folder) ...
langslice gui ~/data/brain1/langslice  # ... or the job folder itself, in the viewer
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

The Projects page lists the projects given on the command line and those
made or opened on this computer (`~/.langslice/recent_projects.jsonl`, one
line per project made or opened, by the window, `langslice project FOLDER
new` or your agent; `LANGSLICE_RECENT_PROJECTS` names another file, or
`off`).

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

## Where the Run tab's words come from

For a run by Claude Code the agent's words come from Claude Code's transcript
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
`work_step` and `work_end` lines LangSlice's engines write from a script or a
tool (an engine, its sections, how many are done). Both become calls of the
viewer's with an `activity` (`script`, `writing`, `waiting`, `looking`,
`reading`, `stopping`, `web`, `shell`, `fit`, `warp`, `search`) and a plain
title; an engine's progress comes as `progress` items with `done` and
`total`. A script that opens a job with `langslice.open_job` or `create_job`
writes a `script_start` line (its path, its process id and its source, up to
32,000 characters) and, when it exits, a `script_end` line (whether an
uncaught exception ended it); the window shows the script running from the
one to the other, and ends it sooner if its process is gone. Its writes
(`script_write`) count as its progress.

## The Export panel

The panel lists the formats of LangSlice's export registry
(`job/exports/formats.py`, those whose `group` is set, `GET exports`) under
the headings of `GROUPS`, each with its one-line description, so a format
added there appears in its group. What each format writes is in
[file formats](../reference/file_formats.md).

## How it works

The page is built from `src/langslice/gui/web/` (React, TypeScript,
Motion) by `npx vite build` into `static/index.html`, `ui.js`, `ui.css` and
`ui-outlines.js` (the worker that reads Review's border rings), which are committed, so installing LangSlice needs no Node.

The window is a page served by `langslice gui` on `127.0.0.1` under a random
address, reachable only from this computer. The agent viewer watches the job folder's files
(`logs/events.jsonl`, `views.jsonl`, `stack.json` and the sections' `section.json`,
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
