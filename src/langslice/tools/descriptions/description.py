"""The shape of a tool's description, and the facts of a run that word it.

Each tool's description is data, one :class:`ToolDescription` per tool, in
the module of its family (``looking``, ``changing``, ``fitting``,
``landmarks``, ``bookkeeping``); ``render`` lays it out for each door.

=================  ===================================================
field              what the model reads
=================  ===================================================
``summary``        the first line
``body``           the paragraphs under it; one that renders empty goes
``arguments``      ``Args:``, one entry per argument the run offers
``returns``        ``Returns:`` and its text
``slots``          passages a fact of the run words: ``${name}``
=================  ===================================================

A text is prose at no indentation, broken into lines as the model reads
it; a line too long for the source ends in a backslash, which joins it to
the next. A text that names a tool is a function of the run's
:class:`~langslice.job.settings.tools_on.ToolsOn` (:data:`Text`) that builds
the text from the pieces whose tools are on; an argument that exists only
where a tool is on names it in ``requires``. A slot is ``${name}``, filled in
the text a function returns.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import KW_ONLY, dataclass, field
from enum import Enum, auto

from langslice.job.plugins import LoadedPlugin, of_spec
from langslice.job.settings.spec import JobSpec
from langslice.job.settings.tools_on import ToolsOn

REQUIRED = inspect.Parameter.empty

Text = str | Callable[[ToolsOn], str]

AGENT_DOOR = "agent"

CLI_DOOR = "cli"


class Offered(Enum):
    """The fact of a run an argument exists in, beside what it needs on."""

    ALWAYS = auto()
    SIZE_CHOSEN = auto()
    VIEW_CHOSEN = auto()
    POSITIONING = auto()
    UNCAPPED = auto()


@dataclass(frozen=True)
class DescriptionFacts:
    """What of a run changes its tools' descriptions and arguments."""

    auto: bool = False
    door: str = AGENT_DOOR
    forced_view: bool = False
    positions: bool = True
    uncapped: bool = False
    on: ToolsOn = ToolsOn()
    plugins: tuple[LoadedPlugin, ...] = ()
    brain_scale: float = 1.0

    @classmethod
    def from_spec(
        cls,
        spec: JobSpec,
        *,
        auto: bool,
        door: str = AGENT_DOOR,
        uncapped: bool | None = None,
        brain_scale: float = 1.0,
    ) -> DescriptionFacts:
        """Return the facts of a run of ``spec``.

        Parameters
        ----------
        spec
            The job's settings.
        auto
            Whether the caller chooses each picture's size.
        door
            The door the run is declared for, ``agent``, ``mcp`` or ``cli``.
        uncapped
            Whether the door caps no call's pictures; None: only the CLI.
        brain_scale
            The job's atlas brain's size next to the adult mouse's.

        Returns
        -------
        DescriptionFacts
            The facts the run's tool descriptions are rendered with.
        """
        plugins = tuple(of_spec(spec))
        if uncapped is None:
            uncapped = door == CLI_DOOR
        return cls(
            auto=auto,
            door=door,
            forced_view=spec.force_view,
            positions=spec.has("position"),
            uncapped=uncapped,
            on=spec.tools_on,
            plugins=plugins,
            brain_scale=brain_scale,
        )


@dataclass(frozen=True)
class PerCap:
    """A passage worded for a door that caps a call's pictures or not."""

    capped: str
    uncapped: str


@dataclass(frozen=True)
class PerDoor:
    """A passage the agent CLI words its own way (how a long call answers)."""

    agent: str
    cli: str


@dataclass(frozen=True)
class Distance:
    """A distance stated for the adult mouse, scaled to the job's brain.

    ``words`` holds ``{}`` where the number of micrometres goes;
    ``mouse_words``, when given, is the passage at the mouse's own scale,
    whose line breaks there.
    """

    um: float
    words: str
    mouse_words: str = ""


Slot = PerCap | PerDoor | Distance


@dataclass(frozen=True)
class Argument:
    """One argument of a tool: its type, its default and its text; with
    ``requires``, the tool that must be on for the run to offer it."""

    annotation: object
    default: object
    text: Text
    _: KW_ONLY
    requires: str = ""
    offered: Offered = Offered.ALWAYS


PICTURE_SIZE_NAME = "resolution"

PICTURE_SIZE = Argument(
    int,
    0,
    """The long edge of each picture in pixels; 0 is the
default size. A larger picture shows finer anatomy and takes more of
your context, about four times as much for twice the edge. A section
picture is never drawn larger than its source, an atlas plane at most
four times larger.""",
    offered=Offered.SIZE_CHOSEN,
)


@dataclass(frozen=True)
class ToolDescription:
    """One tool's description as data (see the module text)."""

    summary: Text
    body: tuple[Text, ...] = ()
    arguments: Mapping[str, Argument] = field(default_factory=dict[str, Argument])
    returns: Text = ""
    slots: Mapping[str, Slot] = field(default_factory=dict[str, Slot])
