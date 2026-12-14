"""The keys a tool's media travels under: plain strings, no imports.

Shared by the tool door (:mod:`langslice.toolbox`, which re-exports them),
the ADK driver (:mod:`langslice.agent`) and the MCP door, so it sits in the
lowest layer every one of them may import.
"""

from __future__ import annotations

TOOL_MEDIA_PARTS_KEY = "images"
