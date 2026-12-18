# `gui/`: the LangSlice window

A loopback page with Projects and a project's Setup, Run and Review & export
tabs. Run is one stage that shows what the agent is working on (the sections
it writes, fits or names, drawn live and deep-zoomable when clicked; the code
of the script it runs; its latest words in a bubble, the regions they name
outlined; a button with the pictures it looked at; what still runs behind it), each brain's progress under it and
the activity log on demand; Review & export shows one section at a time, deep-zoomable
with its atlas borders, takes review comments and writes the exports. The page is a React app in `web/`
built into `static/` (fixed names, no inline script or style, so the content
policy stays `'self'`); the build is committed, so installing LangSlice needs no
Node. The user's page is `docs/developers/gui.md`.

## Layout

- `server.py` (the loopback HTTP server), `window.py` and `app.py` (the
  window around the page, and the `Picker` its page calls for the system's
  dialogs), `dialogs.py` (the same dialogs for a page in a browser: a
  process of the server's opens them), `__init__.py` (`serve`).
- `watch/`: what the window learns from files: a project's file and the
  projects opened on this computer (`projects.py`, with what a chosen folder
  holds), and a job folder's (`jobs.py`, the
  agent's focus, its words, its own calls and the pictures it looked at, from
  a Claude Code transcript (`transcripts.py`) or a Codex session
  (`codex.py`), kept by `seen.py`, what they point at (`pointing.py`), what it
  is doing in plain words (`doing.py`), the scripts it runs from their
  `script_start` and `script_end` lines (`langslice.job.script_run`), the
  review comments).
- `pictures/`: the pictures the window shows, drawn from the core's layers
  (`render.py` queues and keeps them; the overlay as parts `parts.py`; the
  thumbnails and the dark and paper looks `drawing.py`), Review's deep-zoom
  tiles (`tiles.py`, over `core/pictures/tiles.py`) and the atlas borders over
  them as vector rings (`outlines.py`), and the thumbnails of a project's
  image files (`files.py`).
- `forms/`: the Setup page's edits and choices (`projects.py`), the models
  of the agent programs the Agents step offers (`models.py`), what the
  person is looking at, written for the agent (`looking.py`), and the
  exports.
- `web/src/`: `data/` (the polled stores, `run.ts` for jobs and `projects.ts`
  for projects, and the picture loader), `ui/`
  (controls, motion, the sheet dialog, the window's CSS, and `liquid-glass/`: the GlassCard of
  Liquid Glass UI, MIT, copied in with its WebGL2 engine unchanged and its injected rules
  moved to `glass.css`), `stage/` (what the views share: the
  section pictures, the grid of a brain's sections, and `deepzoom/`, the deep-zoom stage: a
  framework-free engine (WebGL2 tiles, camera, gestures, the border rings packed in a worker
  and stroked as vectors, the region under the pointer) and its React wrapper
  `DeepZoomStage`), `views/` (Viewer, the Run tab `RunView`, Journal, the lightbox, ReviewTab
  and its section viewer DeepZoom, on the deep-zoom stage), `panels/` (Projects, Start, Export).
- The page computes nothing the library knows: a project's problems,
  section names and handoff line, the export formats and a brain's progress
  all come from the server.

## Rules

- The window is a separate process from every run (the built-in agent, an MCP
  server, the agent CLI's calls, a benchmark subprocess). It learns everything
  by watching project files and job folders' files: no socket, no relay, no
  import of a run. It
  reads a job as the agent CLI does, never opens it, and nothing imports it but
  `cli/gui.py`.
- It changes no registration. Its only writes: the review
  comments (`review.json`, through `job.review`) and the Export panel (a job's
  `exports/` folder, its `sections/` maps and its `registration.json`, never
  its state, and for QuPath the QuPath projects its sections came from;
  `export/reveal` opens the folder the last export wrote), a project's file, the project's `converted/` folder, where an
  add's slides and QuPath images are converted in the background
  (`ProjectWatch.convert`, through `langslice.job.converting`) before the add
  is written, and the view file (`job/folder/window.py`, written by
  `forms/looking.py`: what the person is looking at, for the agent to read).
  `dialogs/pick` opens the system's file dialog for a page in a browser and
  changes nothing; it is a POST for the token and Origin checks. Every other
  endpoint is GET.
- The window never lists a folder itself: the folder, image and table
  choices are the operating system's dialogs (pywebview's, or the server's
  `dialogs.py` for a browser). The only folder the server reads for the page
  is the one the person just chose for a project (`projects/folder`: whether
  it is empty, a project or taken).
- A project's file is written only through `langslice.job.project`, the
  functions `langslice project` and the main agent use, each write checked
  against the revision it was read at (`ProjectWatch.write` applies the edit
  again when the agent wrote in between). An edit that would add a problem
  (`job.project.problems`) is refused. The window makes no brain's job
  folder and starts no run: the main agent does, from the line the Setup page
  gives to copy. A change the window did not write is marked on the page for
  `watch.projects.MARK_S` seconds.
- The thumbnails route serves only image files the project lists; the tile
  routes (`jobs/<n>/tiles/...`) only sections of the jobs the window lists. Tiles
  are plain GETs, read beside the polled store, not a channel of their own.
- The view file is the window's own words about what the person is
  looking at; it holds folders and names, never a picture or a file's
  content, and is marked closed when the window ends.
- Brains go on agents only by the person's explicit choice; nothing splits
  them automatically.
- Nothing in the window is model-facing. The line it gives to copy is the
  person's to send, and its labels (`gui/labels.py`) are for people. What the
  person writes in the instructions and a brain's notes is kept as written.
- The viewer draws from the same layers as everything else (`core.pictures`)
  and shows each image file whole: it masks nothing out, and adds no
  segmentation and no registration arithmetic of its own.
- Look: neutral graphite around greyscale pictures with one accent colour; the
  agent's words in a serif face, the window's in a sans-serif face
  (`static/tokens.css`). Motion values live in `web/src/ui/motion.ts` and
  `tokens.css` and are the same family.
- Pictures are read through the page's polled store (`web/src/data/run.ts`): the job
  list every 2 s, the shown job every 300 ms, its positioning strip at most
  every 1.5 s. Projects through `web/src/data/projects.ts`: the list every
  2 s, the chosen project every 0.8 s (only its version while unchanged), its
  run every 1.5 s. Do not add a second channel.
