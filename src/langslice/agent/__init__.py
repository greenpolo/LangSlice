"""LangSlice's own agent (``langslice linear run``): an ADK session over the toolbox.

It runs a model over the run's tools (:mod:`langslice.toolbox`) with its
job statement, spend meter, trace and cost (see ``CLAUDE.md`` in this
package). Claude Code, Codex and Antigravity are agents LangSlice does not
own: they reach a job through MCP (:mod:`langslice.mcp`), the ``langslice
job`` commands and the library.
"""
