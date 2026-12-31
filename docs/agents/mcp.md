# The MCP server

`langslice mcp` serves a registration agent the tools it reads with over MCP
(stdio): `start_job`, `show_stack`, `look`, `zoom` and `status`
(`langslice.verbs.tools.SERVED`). None of them writes. The agent does every write
in Python scripts on the library (`langslice.open_job(FOLDER)`,
`job.section(name).placed_at(...)`, `langslice.register(...)`, `job.write(...)`,
`job.mark_damage(...)`, `job.set_landmarks(...)`, `job.submit(...)`), so a host needs
a shell as well as MCP: Claude Code, Antigravity and Codex.

## Configure a host

Configure an MCP host to launch the `langslice` executable from its installed
environment, with `mcp` as its argument. The coding-agent connectors' `register`
agent works through this server ([ready-made setups](cli.md#ready-made-setups)). Every
tool is listed from the start and the list never changes; a tool called before
`start_job` is refused naming it. Use the environment's `Scripts/langslice.exe` on
Windows.

## Start a job

Create a job with `langslice project FOLDER prepare` (or
`langslice.create_job`), then launch the host's agent
with `langslice job FOLDER launch`'s `result.prompt`, which
names the folder and holds the job statement (with the status table once
any section has a position of its own; before that every position is a
placeholder and the table says nothing). The agent calls
`start_job(image_folder="/absolute/path/to/FOLDER")` once for each brain it
was given; its reply says only that the brain is open, its name, its section
count and the pages of its opening (the server's instructions are one short
text, the same for every job). With more than one brain open, every tool takes
`brain`, the name that reply gives. A folder holding
slides has each slide's sections converted into the job folder's
`converted/` first, about half a minute per large scan. The agent must read every `show_stack(page=...)` page before writing.
Tool replies carry their images, within a size budget; a reply says when its
images were shrunk to fit. An agent re-reads every reply on every turn, so a
reply's text leaves out provenance, captions (drawn on the pictures), default
values and repeated settings, keeps three decimals, and names sections by
their short names (`s28` for `hbp-00173_262_902_1322__s28.png`), which every
tool accepts. The full answer is saved in the job folder's `logs/replies/`.

Calls the host makes together run together, side by side with each other and
beside a script's writes, which take the job's lock.

Opening an existing job keeps its saved settings and checkpoint. For a
folder without a job, a new one takes the default settings. The MCP host controls the conversation, model budget
and image history; LangSlice supplies the tools.

