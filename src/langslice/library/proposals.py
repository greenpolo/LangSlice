"""Many proposals at once: the :class:`Proposals` an engine call over several
sections or candidate planes returns.

A batch keeps every proposal in the order it was made and every candidate that
failed with the refusal that says why, so one bad section or plane never
loses the rest. Nothing in a batch is written: ``job.write(batch)`` (or
``job.write(batch.best_per_section(...))``) writes what the script chose.
"""

from __future__ import annotations

import gzip
import os
import pickle
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from langslice.core.refusal import RefusalCode, RefusedError

if TYPE_CHECKING:
    from langslice.library.proposal import Proposal


SAVE_FORMAT = 1
"""The layout :meth:`Proposals.save` writes; a file of another is refused."""

SAVE_COMPRESSION = 1
"""The gzip level of a saved batch. A deformation proposal carries its fields
and full map as float32 and its labels as integers (about 58 MB on a 1536 px
section); the fastest level halves the file, in about a second per 100 MB."""

_GZIP_MAGIC = b"\x1f\x8b"


@dataclass(frozen=True)
class Failed:
    """A candidate that gave no proposal: its section, the plane it was asked
    at (None for the section's own) and the refusal that says why."""

    section: str
    position_mm: float | None
    angles: tuple[float, float] | None
    refusal: RefusedError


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

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Keep the batch in the file *path* for a later script
        (:meth:`load`): every proposal with the digest of the section it was
        computed from, so a write after loading still refuses one whose
        section changed since (``STALE_INPUT``), the job they belong to, and
        the failures. The file is a gzip-compressed pickle
        (:data:`SAVE_COMPRESSION`), written under another name and renamed
        into place, so a reader never opens half of one."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        jobs = {str(Path(p.reach.run.job.layout.folder).resolve()) for p in self.items}
        kept = [
            {
                "id": p.id,
                "digest": p.digest,
                "position_mm": p.position_mm,
                "stored": p.stored,
                "at_position_mm": p.at_position_mm,
                "at_angles": p.at_angles,
                "native_xy": p.native_xy_held,
            }
            for p in self.items
        ]
        held = {
            "format": SAVE_FORMAT,
            "job": next(iter(jobs)) if len(jobs) == 1 else None,
            "items": kept,
            "failed": self.failed,
        }
        partial = target.with_name(f".{target.name}.{os.getpid()}.part")
        with gzip.open(partial, "wb", compresslevel=SAVE_COMPRESSION) as handle:
            pickle.dump(held, handle)
        os.replace(partial, target)
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str], job: Any) -> Proposals:
        """The batch :meth:`save` kept in *path*, its proposals bound to
        *job* (``langslice.open_job(...)``) again, ready to draw and to
        ``job.write``; a folder of saved batches (an engine call's progress)
        reads as one batch, its files in name order. A batch saved from
        another job is refused (``BAD_ARGUMENT``): a filename names a section
        within one job. Read only files of your own: a saved batch is a
        pickle. A batch saved before batches were compressed reads too."""
        from langslice.library.proposal import Proposal

        source = Path(path)
        if source.is_dir():
            parts = [cls.load(part, job) for part in sorted(source.glob("*.pkl"))]
            return cls(
                tuple(item for part in parts for item in part.items),
                tuple(failure for part in parts for failure in part.failed),
            )
        with source.open("rb") as handle:
            compressed = handle.read(2) == _GZIP_MAGIC
        with gzip.open(source, "rb") if compressed else source.open("rb") as handle:
            held = pickle.load(handle)
        if not isinstance(held, dict) or held.get("format") != SAVE_FORMAT:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT, f"{path} is not a saved batch of proposals"
            )
        saved_from = held.get("job")
        here = str(Path(job.folder).resolve())
        if saved_from is not None and saved_from != here:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"{path} holds proposals of the job in {saved_from}, not of {here}",
            )
        section_of = job.section
        made = tuple(
            Proposal(
                id=item["id"],
                digest=item["digest"],
                _at=section_of(item["id"]).reach,
                position_mm=item["position_mm"],
                stored=item["stored"],
                at_position_mm=item["at_position_mm"],
                at_angles=item["at_angles"],
                _native_xy=item["native_xy"],
            )
            for item in held["items"]
        )
        return cls(made, tuple(held["failed"]))

    def for_section(self, section: object) -> Proposals:
        """The proposals of one section (a filename or a ``Section``)."""
        name = str(getattr(section, "id", section))
        return Proposals(
            tuple(proposal for proposal in self.items if proposal.id == name),
            tuple(failure for failure in self.failed if failure.section == name),
        )

    def select(self, include: Sequence[object] = (), exclude: Sequence[object] = ()) -> Proposals:
        """The proposals (and failures) of the sections in *include* (all when
        empty) and not in *exclude*: each a filename, a filename without its
        extension, or a ``Section``, so ``job.write(props.select(exclude=
        ["s065"]))`` writes every section but that one."""

        def names(given: Sequence[object]) -> set[str]:
            return {str(getattr(item, "id", item)) for item in given}

        kept, dropped = names(include), names(exclude)

        def wanted(section: str) -> bool:
            keys = {section, section.rsplit(".", 1)[0]}
            return (not kept or bool(keys & kept)) and not keys & dropped

        return Proposals(
            tuple(proposal for proposal in self.items if wanted(proposal.id)),
            tuple(failure for failure in self.failed if wanted(failure.section)),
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
