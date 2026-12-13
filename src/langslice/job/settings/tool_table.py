"""The tools a job can have, and what of them can be switched off.

One :class:`ToolDef` per agent tool (the verbs of
:data:`langslice.toolbox.catalog.VERBS`, which binds each to its operation):
whether it writes, its task group, when a spec has it (``when``), whether it
can be switched off at all (``essential``) and what it needs while it is on
(``needs``). Every door is built from this list.

A job's ``disabled`` list
(:attr:`langslice.job.settings.spec.JobSpec.disabled`) takes tools off on top
of what its tasks and switches give: ``"zoom"`` is the tool, whole.

The valid names are derived from this table (:func:`valid_names`).
:func:`refusal` says, in one line, why a list cannot work; the spec refuses
it when it is made. The text a tool appears in is built for the job's tools
(:class:`langslice.job.settings.tools_on.ToolsOn`).

The registration engines are no tools: a script calls them
(``langslice.engines``) and writes what they propose.

A job that loads tools of the user's own (``JobSpec.plugins``,
:mod:`langslice.job.plugins`) has them beside these: :func:`tools_for`
is the per-spec view (:data:`TOOLS` plus those tools), and the functions
below that take a *spec* or *tools* read it. Without any every answer is
the one :data:`TOOLS` gives.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Protocol

from langslice.core.tool_kinds import GROUPS as GROUPS
from langslice.core.tool_kinds import Group, Kind


def positions_on(spec: Any) -> bool:
    """Whether a run may write positions or cutting angles: the Positioning task, or the
    stack's cutting angles left to the agent (``transform.angles``)."""
    return bool(spec.has("position") or (spec.has("transform") and spec.transform.angles))


ANGLES = "angles"


def _always(_spec: Any) -> bool:
    return True


class _Tasks(Protocol):
    """A job's settings, as far as a task switch reads them."""

    def has(self, task: str, /) -> bool: ...


def _has_any(tasks: tuple[str, ...], spec: _Tasks) -> bool:
    """Return whether a run of *spec* has any of *tasks* switched on."""
    return any(spec.has(task) for task in tasks)


def _task_on(*tasks: str) -> Callable[[_Tasks], bool]:
    """Return the switch of a tool that any of *tasks* turns on."""
    return partial(_has_any, tasks)


@dataclass(frozen=True)
class ToolDef:
    """One tool, as far as a spec can switch it (see the module text)."""

    name: str
    kind: Kind
    group: Group
    when: Callable[[Any], bool] = _always
    long: bool = False
    scripting: bool = False
    essential: bool = False
    needs: tuple[tuple[str, ...], ...] = ()
    writes: tuple[str, ...] = ()

    def is_on(self, spec: Any) -> bool:
        """Whether a run of *spec* has this tool: its ``when`` and not
        switched off (disabled, or with all it writes frozen)."""
        return bool(self.when(spec)) and not is_off(spec.switched_off, self.name)


TOOLS: dict[str, ToolDef] = {
    tool.name: tool
    for tool in (
        ToolDef("look", "read", "Common", essential=True),
        ToolDef("zoom", "read", "Common"),
        ToolDef("make_image", "write", "Common", long=True),
        ToolDef("status", "read", "Common", essential=True),
        ToolDef("machine", "read", "Common"),
        ToolDef("review_comments", "read", "Common"),
        ToolDef("mark_damage", "write", "Common", writes=("damage",)),
        ToolDef(
            "set_landmarks",
            "write",
            "Nonlinear",
            when=_task_on("nonlinear"),
            needs=(("landmark_triangulation",),),
            writes=("deformation",),
        ),
        ToolDef(
            "landmark_triangulation",
            "write",
            "Nonlinear",
            when=_task_on("nonlinear"),
            needs=(("set_landmarks",),),
            writes=("deformation",),
        ),
        ToolDef("submit", "write", "Common", essential=True),
        ToolDef("export_maps", "read", "Common", scripting=True, long=True),
    )
}


def tools_for(spec: Any = None) -> Mapping[str, ToolDef]:
    """The tools a job of *spec* can have: :data:`TOOLS`, then the tools of the
    tools its ``plugins`` add (:mod:`langslice.job.plugins`; loaded when not
    yet, ``PluginError`` -- a ``ValueError`` -- when one cannot be). Without
    any, :data:`TOOLS` itself."""
    if not getattr(spec, "plugins", None):
        return TOOLS
    from langslice.job import plugins

    return {**TOOLS, **plugins.tool_defs(spec)}


def valid_names(spec: Any = None) -> list[str]:
    """Every name a ``disabled`` list takes, in table order: the tools that can
    be switched off, the tools of *spec*'s plugins after the native ones."""
    return [tool.name for tool in tools_for(spec).values() if not tool.essential]


def catalog(spec: Any = None) -> list[dict[str, Any]]:
    """The tools a host dialog can offer to switch off, in table order: name,
    group, kind, whether the tool can be disabled (``essential`` tools cannot)
    and what it needs (groups of names, one of each on). Plain data."""
    return [
        {
            "name": tool.name,
            "group": tool.group,
            "kind": tool.kind,
            "disableable": not tool.essential,
            "needs": [list(group) for group in tool.needs],
        }
        for tool in tools_for(spec).values()
    ]


def off_names(spec: Any) -> list[str]:
    """Every name that is off for *spec*: its ``disabled`` list, then the tools
    the job's ``plugins`` add that its atlas or plane does not fit
    (:func:`langslice.job.plugins.not_offered`), so no text names them, then
    the tools the run has that can change
    nothing because everything they write (:attr:`ToolDef.writes`) is frozen
    on every section
    (:attr:`~langslice.job.settings.spec.JobSpec.frozen_everywhere`).
    A tool a task switched off is not listed: it is not in the run at all."""
    names = list(spec.disabled)
    if getattr(spec, "plugins", None):
        from langslice.job import plugins

        names.extend(plugins.not_offered(spec))
    if not spec.frozen:
        return list(dict.fromkeys(names))
    everywhere = spec.frozen_everywhere
    for tool in tools_for(spec).values():
        if tool.writes and set(tool.writes) <= everywhere and tool.when(spec):
            names.append(tool.name)
    return list(dict.fromkeys(names))


def is_off(disabled: Collection[str], name: str) -> bool:
    """Whether the tool *name* is switched off by *disabled*."""
    return name in disabled


def _either(names: list[str]) -> str:
    return ", ".join(names[:-1]) + " or " + names[-1] if len(names) > 1 else names[0]


def check_names(names: list[Any], spec: Any = None) -> str | None:
    """Why *names* hold a name no tool has, or a tool that cannot
    be switched off; None when they do not. *spec*: the job whose plugin
    tools are valid names too."""
    known = set(valid_names(spec))
    for name in names:
        if name in known:
            continue
        held = tools_for(spec).get(str(name))
        if held is not None and held.essential:
            return (
                f"disabled: {name} cannot be disabled (the run needs it); the tools that "
                f"can be: {', '.join(valid_names(spec))}"
            )
        return (
            f"disabled: unknown name {name!r}; the valid names are {', '.join(valid_names(spec))}"
        )
    return None


def refusal(spec: Any) -> str | None:
    """One line saying why *spec*'s disabled list cannot work, or None when
    it can. The checks, in order: the names; a tool that is on keeps what it
    needs."""
    disabled = spec.disabled
    if not disabled:
        return None
    reason = check_names(disabled, spec)
    if reason is not None:
        return reason
    for tool in tools_for(spec).values():
        if not tool.is_on(spec):
            continue
        for group in tool.needs:
            if all(is_off(disabled, name) for name in group):
                return (
                    f"disabled: {tool.name} is on and needs {_either(list(group))}, "
                    f"which {'is' if len(group) == 1 else 'are'} off; turn "
                    f"{tool.name} off too or keep {_either(list(group))} on"
                )
    return None
