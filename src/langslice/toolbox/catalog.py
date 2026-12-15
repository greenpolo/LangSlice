"""Every tool and the operation it calls: the one list the doors are built from.

One :class:`Verb` per agent tool (:func:`langslice.toolbox.build.build_tools`
builds these names): whether it writes and the task group a host shows it
under. What else is known of a tool (its group, whether its calls are long)
is the job's tool table, :data:`langslice.job.settings.tool_table.TOOLS`.
Every run has every tool whatever its tasks: what the person wants left
alone reaches the agent as an instruction in the job statement.

Every door is generated from this list: the agent tools and the MCP tools
(``build_tools`` builds the verbs :func:`enabled` names for the run, in this
order, each one declared by :mod:`langslice.tools.descriptions.render`), the
agent CLI (``langslice job FOLDER schema``, and the four tools it runs:
``status``, ``machine``, ``review-comments``, ``export-maps``), the library's job methods
and the job folder's reference card.
"""

from __future__ import annotations

from langslice.job.settings.tool_table import TOOLS
from langslice.tools.pipeline import Verb

__all__ = ["VERBS", "enabled"]


VERBS: dict[str, Verb] = {
    name: Verb(name, tool.kind, tool.group, tool) for name, tool in TOOLS.items()
}


def enabled(*, scripting: bool = False) -> list[str]:
    """The verbs every run has, in :data:`VERBS` order: the tools every door
    builds. The scripting verbs (``Verb.scripting``) only with *scripting*: the
    agent CLI's and the library's toolbox, never the agent tools or MCP."""
    return [name for name, tool in TOOLS.items() if scripting or not tool.scripting]
