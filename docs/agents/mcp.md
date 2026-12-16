# The MCP server

`langslice mcp` serves a registration agent the tools it looks with over MCP
(stdio): `start_job`, `show_stack`, and of the job's tools `look`, `zoom`,
`set_landmarks`, `status`, `machine` and `submit` (`langslice.verbs.served`). The
agent does the rest of the work in Python scripts on the library (`langslice.open_job(FOLDER)`, `job.section(name).placed_at(...)`,
`langslice.register(...)`, `job.write(...)`), so a host needs a shell as well as MCP: Claude Code, Antigravity and Codex.

## Configure a host

Configure an MCP host to launch the `langslice` executable from its installed
environment, with `mcp` as its argument. The coding-agent connectors' `register`
agent works through this server ([ready-made setups](cli.md#ready-made-setups)). The server
advertises that its tool list changes, so a host takes the job's tools once
`start_job` has opened it. Use the environment's `Scripts/langslice.exe` on
Windows.

## Start a job

Create a job with `langslice job FOLDER init`, then launch the host's agent
with `langslice job FOLDER launch`'s `result.prompt`, which
names the folder and holds the job statement (with the status table once
any section has a position of its own; before that every position is a
placeholder and the table says nothing). The agent calls
`start_job(image_folder="/absolute/path/to/FOLDER")`; its reply says only that
the job is open, its section count and the pages of its opening (the server's
instructions are one short text, the same for every job). A folder holding
slides has each slide's sections converted into the job folder's
`converted/` first, about half a minute per large scan. The agent must read every `show_stack(page=...)` page before writing.
Tool replies include images directly; pages and replies have a size budget,
and a reply reports when its images were reduced to fit. A reply's text is the
tool's answer without its provenance (input files and digests, engine
settings, calibration, run time, the stack's order, the full status rows of the
sections it changed, settings repeated per section, `submit`'s copy of the
status table) and without picture captions, which are written into the
pictures: an agent re-reads every reply on every turn. A transform or a warp's
displacement is one short line, a section drawn in the reply's pictures leaves
its transform to the picture's caption, default values (not flipped, not
mirrored, not damaged) are left unsaid, numbers keep three decimals, and
sections go by their short names (`s28` for
`hbp-00173_262_902_1322__s28.png`), which every tool accepts. A fit answered
without pictures says what it wrote and that nobody has looked at it, and none
of its numbers: a transform cannot tell a fit that landed from one millimetres
off. `settings` keep only what LangSlice chose for the call (`nissl` resolved
to `template`). `status` names each section's transform by its `kind` and its warp by its
`method`, and says a position's source only while it is
still `initial`. The full answer is saved in the job folder's `logs/replies/`,
for scripts and people. An MCP host reads files with its own tools.

Calls the host makes together run together: reads side by side, each write
alone, a long fit computing beside the other calls and saving under the job's
lock.

Opening an existing job keeps its saved settings and checkpoint. For a
folder without a job, the server's job flags set the defaults. The MCP host controls the conversation, model budget
and image history; LangSlice supplies the tools.

