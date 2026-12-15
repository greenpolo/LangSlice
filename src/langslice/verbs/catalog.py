"""Every tool and the operation it calls: the one list the doors are built from."""

from __future__ import annotations

from langslice.job.settings.tool_table import TOOLS
from langslice.verbs.pipeline import Verb

__all__ = ["VERBS", "enabled"]


VERBS: dict[str, Verb] = {
    name: Verb(name, tool.kind, tool.group, tool) for name, tool in TOOLS.items()
}


def enabled(*, scripting: bool = False) -> list[str]:
    """The verbs every run has, in :data:`VERBS` order; the scripting verbs only with *scripting*
    (the agent CLI's and the library's toolbox).
    """
    return [name for name, tool in TOOLS.items() if scripting or not tool.scripting]
