"""The shape of a tool's description, and the facts of a run that word it.

Each tool's description is data, one :class:`ToolDescription` per tool, in
the module of its family (``looking``, ``changing``, ``landmarks``,
``bookkeeping``): its ``text`` (the first line is the summary; the
paragraphs under it follow a blank line), its ``arguments`` and what it
``returns``, as the model reads them; ``render`` lays them out for each door.
What a door words its own way is a :class:`PerCap` passage (a door that caps a
call's pictures or not), and which arguments a run offers is each argument's
:class:`Offered` fact.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from enum import Enum, auto

from langslice.job.settings.spec import JobSpec

REQUIRED = inspect.Parameter.empty

AGENT_DOOR = "agent"

CLI_DOOR = "cli"


class Offered(Enum):
    """The fact of a run an argument exists in."""

    ALWAYS = auto()
    SIZE_CHOSEN = auto()
    VIEW_CHOSEN = auto()
    UNCAPPED = auto()


@dataclass(frozen=True)
class DescriptionFacts:
    """What of a run changes its tools' descriptions and arguments.

    ``door`` names the door the run is declared for and ``brain_scale`` the
    job's atlas brain's size next to the adult mouse's; neither changes a
    description's words.
    """

    auto: bool = False
    door: str = AGENT_DOOR
    forced_view: bool = False
    uncapped: bool = False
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
        if uncapped is None:
            uncapped = door == CLI_DOOR
        return cls(
            auto=auto,
            door=door,
            forced_view=spec.force_view,
            uncapped=uncapped,
            brain_scale=brain_scale,
        )


@dataclass(frozen=True)
class PerCap:
    """A passage worded for a door that caps a call's pictures or not."""

    capped: str
    uncapped: str


Text = str | PerCap


@dataclass(frozen=True)
class Argument:
    """One argument of a tool: its type, its default and its text."""

    annotation: object
    default: object
    text: Text
    _: KW_ONLY
    offered: Offered = Offered.ALWAYS


PICTURE_SIZE_NAME = "resolution"

PICTURE_SIZE = Argument(
    int,
    0,
    "Long edge px (0=default).",
    offered=Offered.SIZE_CHOSEN,
)


@dataclass(frozen=True)
class ToolDescription:
    """One tool's description as data (see the module text)."""

    text: str
    arguments: Mapping[str, Argument] = field(default_factory=dict[str, Argument])
    returns: Text = ""
