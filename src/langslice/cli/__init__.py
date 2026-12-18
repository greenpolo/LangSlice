"""The ``langslice`` command (``langslice.cli:main``) and its subcommands.

:mod:`.parser` builds the command; one module per command group: ``linear``, ``mcp``, ``job``
(the job-folder commands of a coding agent), ``project``, ``gui``, ``window`` and
``transcripts`` (``session-end``).
"""

from langslice.cli.parser import main

__all__ = ["main"]
