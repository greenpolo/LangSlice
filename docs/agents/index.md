# For agents

These pages are written for an AI agent that installs or drives LangSlice for
a user. They are reference, literal to the code. People start at the front
page instead.

| Page | Read it to |
|---|---|
| [Install LangSlice (for agents)](install.md) | Find conda, install LangSlice, check it, and connect it to Codex, Claude Code or Antigravity |
| [The job commands: `langslice job`](cli.md) | Build a project (`langslice project`), launch its agents, read a brain's status and export its results |
| [The MCP server](mcp.md) | Serve the tools to an MCP host and open a job there |

A project (`langslice-project.json` in a folder the user chose) lists an
experiment's brains, the agents that register them and what they are asked;
the user edits it in the LangSlice window (`langslice gui`) and you with
`langslice project FOLDER COMMAND`. Each brain is a job folder,
`brains/<brain>/` in the project (a job made from one image folder alone is
`<images>/langslice/`), and every interface works through it with the same
registration verbs:

| Interface | Who drives it | Entry point |
|---|---|---|
| Agent CLI | The main session of a coding agent with a shell (Claude Code, Antigravity, Codex): it reads or builds the project, launches the registration agents and checks the result; it runs no registration tool | `langslice project FOLDER COMMAND`, `langslice job FOLDER COMMAND` |
| MCP | An agent in an MCP host, or a coding agent's `register` subagent | `langslice mcp` |
| Python | A script: the `register` agent's own, or a coding agent's workflow | `import langslice` (`help(langslice)`) |

Rules for a main session that sets up a registration (the connectors'
`register-brain` skill holds them in full):

- Never register sections yourself. Read or build the project, launch one
  registration agent per agent of the project, check the result.
- Put what the user says about one brain in its notes (`set --brain NAME
  notes=TEXT`) and what holds for every brain in the instructions (`set
  instructions=TEXT`). Pass each agent's prompt (`langslice project FOLDER
  launch`, `result.agents`) to its registration agent unchanged.
- Run `launch` again for every launch; it reflects the brains as they stand.
- Check the result by looking at the saved pictures, not only the agent's
  summary.
