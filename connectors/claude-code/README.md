# LangSlice plugin for Claude Code

Registers histology sections to a BrainGlobe atlas from Claude Code, on the
user's own Claude subscription (LangSlice never handles Claude credentials).
The plugin is skills for the normal Claude Code session plus registration
subagents that each register exactly one brain. It bundles LangSlice's MCP
server (`.mcp.json`: the `langslice` executable with `mcp`, the server
Claude Desktop uses, [`docs/agents/mcp.md`](../../docs/agents/mcp.md)), and
the skills use the `langslice job` command line to set a job up and check it
([`docs/agents/cli.md`](../../docs/agents/cli.md)). A registration subagent
never runs `langslice job`: it registers with the MCP tools, and the scripting
one also with scripts of its own.

## Install

LangSlice itself must be installed first (the conda environment of
`environment.yml`). Claude Code must then find `langslice` on PATH: the MCP server runs `langslice mcp`, the hook runs
`langslice`, and the skills run `langslice job`.
Claude Desktop reads PATH from the login shell (`$SHELL -ilc`) on macOS and
Linux, and from the user and system environment variables on Windows.

In the Claude desktop app: Customize > Plugins > Add > Add marketplace >
Add from a repository, enter `greenpolo/LangSlice`, then install the
LangSlice plugin. On Windows, the desktop app's marketplace actions need Git
for Windows. Or in a terminal:

```bash
claude plugin marketplace add greenpolo/LangSlice
claude plugin install langslice@langslice
```

Then, in a new session, ask Claude to "Set up LangSlice." The
`langslice:setup` skill finds `langslice` (on PATH, else in a conda
environment named `langslice`), appends its folder to PATH (a guarded line in
`~/.zprofile` and `~/.zshrc` for zsh; in `~/.bashrc` and the bash login file
for bash; the user `Path` on Windows), and adds
`"mcp__plugin_langslice_langslice"` to `permissions.allow` in
`~/.claude/settings.json`. Until then the MCP server fails to start. Restart
the app afterwards.

The marketplace is `.claude-plugin/marketplace.json` at the repository root;
it points at this folder. To try it from a checkout:
`claude --plugin-dir connectors/claude-code`.

## What is inside

| Part | For | What it is |
| --- | --- | --- |
| skill `langslice:register-brain` | main session | prepares the job from the user's choices (tasks, atlas, `--registration FILE`, pixel size), launches one subagent, then checks `status`, `registration.json`, the exports and the pictures, and handles export. It never registers itself. |
| skill `langslice:setup` | main session, once | puts `langslice`'s folder on PATH and allows LangSlice's MCP tools in `~/.claude/settings.json` |
| agent `langslice:register` | registers one brain | only LangSlice's MCP tools (`mcp__plugin_langslice_langslice__*`), whose replies carry the pictures; no shell, no file writes, no web |
| agent `langslice:register-scripting` | registers one brain | LangSlice's MCP tools, and Bash, Read, Write, Edit and the web for scripts of its own with the LangSlice Python library, run with the job's own Python (`env/` in the job folder), into which it may install packages |
| MCP server `plugin:langslice:langslice` | both registration agents | `langslice mcp`, started with the session; its tools are also listed in the main session, which leaves them to the subagent |
| `.claude-plugin/icon.png` | the plugin directory listing | LangSlice's logo, a copy of `assets/logo/logomark_light_512.png` |
| hook `SubagentStop` | every registration subagent | `langslice session-end --harness claude-code` copies the subagent's transcript into the job's `trace/` folder |

The role split is deliberate. The main session owns everything around the
registration (choices, job, checking, import and export with ABBA and other
software); registration is always a subagent's. A subagent has one job and a
one fixed system prompt, the same for every job; the job itself (LangSlice's
job statement, the user's notes) is the message that launched them, made by
`langslice job <folder> launch --role register` (or `register-scripting`) and
passed on unchanged. The job card (`AGENTS.md` in the job folder) is the
scripting subagent's reference.

The registration skills (`registration-playbook`, `placement`,
`damage-and-masks`, `landmarks`, `choosing-engines`) teach the subagents how
to register, with example pictures. Both subagents preload all five (`skills`
in their frontmatter, injected in full when the subagent starts) and have no
`Skill` tool, so no other skill reaches them (below); `Read` lets `register`
open the example pictures. The skills' one source is `src/langslice/skills/`; each connector
carries a copy, written by `packaging/build_connector_skills.py` and checked by `tests/test_connector_skills.py`.

Both start with `start_job(image_folder=<folder>)`, named in the launch
message, which also holds LangSlice's job statement for the job (the one its
own agent gets) and the user's notes; they read the opening pictures with
`show_stack`. `register-scripting`'s launch message adds a paragraph on
scripts: the job's own Python (made by `launch`), how to install a package
into it, and how a script opens the job. Each launch
message is also saved in the job's `logs/launches/`, and the hook checks the
subagent's first message against those files
([`docs/agents/cli.md`](../../docs/agents/cli.md)).

The MCP server holds one job at a time for the session, so one registration
subagent runs at a time per Claude Code session; brains registered side by
side each need a Claude Code session of their own. It sends no progress during
a long verb; `.mcp.json` sets the server's `timeout` to 24 hours, which also
keeps Claude Code from aborting a call that is silent for 30 minutes (its
idle limit for stdio servers), so a call longer than 24 hours is aborted.
Tool calls the subagent makes together run side by side: reads at once, each
write alone under the job folder's lock.

## Sandboxing

Each agent has a strict `tools` allowlist, `model: inherit` and
`omitClaudeMd: true` (the subagent starts without your user, project and local
CLAUDE.md files; managed policy files still load).

- `register`: `mcp__plugin_langslice_langslice__*, Read`.
- `register-scripting`: `mcp__plugin_langslice_langslice__*, Bash, Read, Write, Edit, WebFetch, WebSearch`.

What a registration subagent sees of your own setup:

- Skills: none but LangSlice's five. Claude Code offers every user, project
  and plugin skill through the `Skill` tool (frontmatter `skills` only
  preloads; it restricts nothing), so the agents leave `Skill` out and
  preload all five instead. `tests/test_connector_agents.py` holds this.
- MCP servers and tools: only those in `tools`.
- CLAUDE.md files: none (`omitClaudeMd`).
- Output style: none; a subagent runs its own system prompt.
- Hooks: your settings' tool hooks (`PreToolUse`, `PostToolUse`) still run on
  the subagent's tool calls; a plugin agent cannot turn them off
  (`hooks` is ignored in plugin agents).

A run without a chat (`claude -p --agent langslice:register`) makes the agent
the session itself, so the session's setup does reach it: `omitClaudeMd` is
ignored there, and your output style and `SessionStart` hooks apply. The
agent file's `skills` are not preloaded there either, and with no `Skill`
tool the agent would register without them: pass the five skills' text with
`--append-system-prompt-file`. Start such a run in a folder outside your
projects, with `--setting-sources project --plugin-dir <this folder>` and
`ENABLE_CLAUDEAI_MCP_SERVERS=false`. Not `--strict-mcp-config`: it drops the
plugin's own MCP server too. `--no-session-persistence` stops Claude Code
saving every picture a tool returns and adding its file path (about 200
characters per picture) to the agent's context; the run's `stream-json`
output is then its record.

Claude Code asks before each MCP tool call unless a permission rule allows
it; `"allow": ["mcp__plugin_langslice_langslice"]` in a settings file allows
every LangSlice MCP tool, and the `setup` skill adds it to the user's
settings.

Claude Code can also attach its advisor tool (a second model the agent may
consult) to every agent, these included; neither `tools` nor
`disallowedTools` in an agent file removes it. Turn it off with
`CLAUDE_CODE_DISABLE_ADVISOR_TOOL=1`, in the shell or in a settings file's
`env` (`"env": {"CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1"}`, honored from
project settings too). It applies to the whole session, main agent included.

The main session may pass a model and an effort level when it starts a
subagent (the Agent tool's `model` and `effort`); otherwise the subagent
inherits the session's.

A plugin agent cannot restrict Bash to one command (a `Bash(langslice *)`
entry in `tools` is not honored per command; `permissionMode` and `hooks` are
ignored in plugin agents). To make `register-scripting` run only the job's
own Python, add permission rules to a settings file, for example
`.claude/settings.local.json` of a dedicated working directory. They apply to
the whole session, main agent included:

```json
{
  "permissions": {
    "defaultMode": "dontAsk",
    "allow": [
      "mcp__plugin_langslice_langslice",
      "Bash(langslice job *)",
      "Bash(\"/data/brains/M04/langslice/env/bin/python\" *)",
      "Read(//data/brains/M04/**)"
    ]
  }
}
```

`dontAsk` denies every call that no rule allows, so only LangSlice's MCP
tools, the main session's `langslice job` commands, the job's own Python
(each part of a compound command must match) and reading under the named path
run. Replace the paths with your job folder's (`//` starts an absolute path;
the launch message names the interpreter, `env\Scripts\python.exe` on
Windows). It also needs `Edit(//data/brains/M04/**)`, and the main
session needs whatever else it should be allowed to do. Allowing that Python
allows any script the agent writes.
