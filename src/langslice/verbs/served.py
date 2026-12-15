"""The tools the MCP door serves.

An agent registers a brain in Python scripts on the library
(``langslice.open_job``), where every tool is a method of the job. Over MCP it
keeps the tools whose answer is a picture it looks at or a step that ends the
work: ``look`` and ``zoom`` (pictures in the reply), ``set_landmarks`` (pairs it
picks while looking), ``status``, ``machine`` (what the computer is doing) and
``submit``. ``start_job`` and
``show_stack`` are the door's own.
"""

from __future__ import annotations

SERVED = ("look", "zoom", "set_landmarks", "status", "machine", "submit")
