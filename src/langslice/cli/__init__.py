"""The ``langslice`` command (``langslice.cli:main``) and its subcommands.

:mod:`.parser` builds the command; one module per command group: ``linear``
(the built-in agent's run), ``mcp`` (the MCP server), ``job`` (the job-folder
commands of a coding agent), ``gui`` (the LangSlice window) and
``transcripts``.
"""

from langslice.cli.parser import main

__all__ = ["main"]
