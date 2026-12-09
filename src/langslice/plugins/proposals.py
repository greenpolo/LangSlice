"""Many proposals at once: the :class:`Proposals` an engine call over several
sections or candidate planes returns.

A batch keeps every proposal in the order it was made and every candidate that
failed with the refusal that says why, so one bad section or plane never
loses the rest. Nothing in a batch is written: ``job.write(batch)`` (or
``job.write(batch.best_per_section(...))``) writes what the script chose.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, overload

from langslice.core.refusal import Refused

if TYPE_CHECKING:
    from langslice.plugins.proposal import Proposal


@dataclass(frozen=True)
class Failed:
    """A candidate that gave no proposal: its section, the plane it was asked
    at (None for the section's own) and the refusal that says why."""

    section: str
    position_mm: float | None
    angles: tuple[float, float] | None
    refusal: Refused


@dataclass(frozen=True)
class Proposals(Sequence["Proposal"]):
    """An ordered batch of proposals, not written, with the candidates that failed.

    Attributes
    ----------
    items
        The proposals, in the order the call made them.
    failed
        The candidates that gave none, each with its refusal.
    """

    items: tuple[Proposal, ...] = ()
    failed: tuple[Failed, ...] = field(default=())

    @overload
    def __getitem__(self, index: int) -> Proposal: ...

    @overload
    def __getitem__(self, index: slice) -> Proposals: ...

    def __getitem__(self, index: int | slice) -> Proposal | Proposals:
        if isinstance(index, slice):
            return Proposals(self.items[index])
        return self.items[index]

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[Proposal]:
        return iter(self.items)

    def __repr__(self) -> str:
        sections = len({proposal.id for proposal in self.items})
        return f"Proposals({len(self.items)} over {sections} section(s), {len(self.failed)} failed)"

    def for_section(self, section: object) -> Proposals:
        """The proposals of one section (a filename or a ``Section``)."""
        name = str(getattr(section, "id", section))
        return Proposals(
            tuple(proposal for proposal in self.items if proposal.id == name),
            tuple(failure for failure in self.failed if failure.section == name),
        )

    @property
    def by_section(self) -> dict[str, Proposals]:
        """The batch split by section, in the order the sections first appear."""
        names = list(dict.fromkeys(proposal.id for proposal in self.items))
        return {name: self.for_section(name) for name in names}

    def best_per_section(self, score: Callable[[Proposal], float]) -> Proposals:
        """One proposal per section: the one *score* rates highest. A score
        ranks candidates to look at; the picture of each decides what is
        written (``proposal.picture()``, ``job.pictures.sheet``)."""
        return Proposals(
            tuple(max(held, key=score) for held in self.by_section.values() if len(held))
        )

    def pictures(self) -> list[object]:
        """Each proposal's picture, not saved (``job.pictures.sheet`` tiles
        them, ``job.pictures.show`` saves them)."""
        return [proposal.picture() for proposal in self.items]
