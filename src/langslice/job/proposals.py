"""Many proposals at once: the :class:`Proposals` an engine call over several sections or
candidate planes returns.
"""

from __future__ import annotations

import os
import pickle
import struct
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, overload

from langslice.core.refusal import RefusalCode, RefusedError

if TYPE_CHECKING:
    from langslice.job.proposal import Proposal
    from langslice.job.section import Section


SAVE_FORMAT = 2
"""The layout :meth:`Proposals.save` writes; a file of another is refused."""


@dataclass(frozen=True)
class _Packing:
    """How a saved batch lies in its file: *magic*, the count of arrays, then the batch's pickle
    (protocol 5, its arrays taken out of it) and each array in turn. Each of those is its length
    in bytes, then Blosc frames of at most *frame_bytes* of it, each behind its own two lengths
    (unpacked, packed): Zstandard at *level* with the bytes shuffled by the array's item size.

    A deformation proposal carries its fields as float32, its full map as float64 and its labels
    as integers, 65 MB on a 1536 px section. The fields are close to noise in their low bytes, so
    no fast packing takes them far under 53 MB; this one gets there in a twentieth of a second, a
    frame at a time, where gzip's fastest level takes a second and a half.
    """

    magic: bytes = b"LSPROPS2"
    level: int = 1
    frame_bytes: int = 1 << 24
    most_item_bytes: int = 255


PACKING = _Packing()
_LENGTH = struct.Struct("<Q")


def _write_packed(handle: IO[bytes], data: memoryview, item_bytes: int) -> None:
    """Write *data* (bytes) to *handle* as :class:`_Packing` lays one array out."""
    import imagecodecs

    handle.write(_LENGTH.pack(data.nbytes))
    for low in range(0, data.nbytes, PACKING.frame_bytes):
        part = bytes(data[low : low + PACKING.frame_bytes])
        packed = imagecodecs.blosc_encode(
            part,
            level=PACKING.level,
            compressor="zstd",
            shuffle=1,
            typesize=item_bytes if item_bytes <= PACKING.most_item_bytes else 1,
            numthreads=1,
        )
        handle.write(_LENGTH.pack(len(part)))
        handle.write(_LENGTH.pack(len(packed)))
        handle.write(packed)


def _read(handle: IO[bytes], count: int) -> bytes:
    """The next *count* bytes of a saved batch; ``BAD_ARGUMENT`` where the file ends early."""
    held = handle.read(count)
    if len(held) != count:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, "the saved batch of proposals is cut short")
    return held


def _length(handle: IO[bytes]) -> int:
    """The next length of a saved batch."""
    return int(_LENGTH.unpack(_read(handle, _LENGTH.size))[0])


def _read_packed(handle: IO[bytes]) -> bytearray:
    """One array of a saved batch (:func:`_write_packed`), writable."""
    import imagecodecs

    held = bytearray(_length(handle))
    into = memoryview(held)
    low = 0
    while low < len(held):
        size, packed = _length(handle), _length(handle)
        imagecodecs.blosc_decode(_read(handle, packed), numthreads=1, out=into[low : low + size])
        low += size
    return held


@dataclass(frozen=True)
class Failed:
    """A candidate that gave no proposal: its section, the plane it was asked at (None for the
    section's own) and the refusal.
    """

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
        """Keep the batch in the file *path* for a later script (:meth:`load`): every
        proposal with the digest of the section it was computed from, so a write after
        loading still refuses one whose section changed since (``STALE_INPUT``), the job
        they belong to, and the failures. The file is a pickle with its arrays packed beside
        it (:class:`_Packing`), written under another name and renamed into place, so a
        reader never opens half of one.
        """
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
        arrays: list[pickle.PickleBuffer] = []
        pickled = pickle.dumps(held, protocol=5, buffer_callback=arrays.append)
        partial = target.with_name(f".{target.name}.{os.getpid()}.part")
        with partial.open("wb") as handle:
            handle.write(PACKING.magic)
            handle.write(_LENGTH.pack(len(arrays)))
            _write_packed(handle, memoryview(pickled), 1)
            for array in arrays:
                _write_packed(handle, array.raw(), memoryview(array).itemsize)
        os.replace(partial, target)
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str], job: Any) -> Proposals:
        """The batch :meth:`save` kept in *path*, its proposals bound to *job*
        (``langslice.open_job(...)``) again, ready to draw and to ``job.write``; a folder
        of saved batches (an engine call's progress) reads as one batch, its files in name
        order. A batch saved from another job is refused (``BAD_ARGUMENT``). Read only
        files of your own: a saved batch is a pickle.
        """
        from langslice.job.proposal import Proposal

        source = Path(path)
        if source.is_dir():
            parts = [cls.load(part, job) for part in sorted(source.glob("*.pkl"))]
            return cls(
                tuple(item for part in parts for item in part.items),
                tuple(failure for part in parts for failure in part.failed),
            )
        with source.open("rb") as handle:
            if handle.read(len(PACKING.magic)) != PACKING.magic:
                raise RefusedError(
                    RefusalCode.BAD_ARGUMENT, f"{path} is not a saved batch of proposals"
                )
            arrays = _length(handle)
            pickled = _read_packed(handle)
            held = pickle.loads(pickled, buffers=[_read_packed(handle) for _ in range(arrays)])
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
            ).lightened()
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
        """The proposals (and failures) of the sections in *include* (all when empty) and not
        in *exclude*: each a filename, a filename without its extension, or a ``Section``,
        so ``job.write(props.select(exclude=["s065"]))`` writes every section but that
        one.
        """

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

    def where(self, keep: Callable[[Proposal], bool]) -> Proposals:
        """The proposals *keep* answers True for, so a script fits again only the sections that
        need it::

            out = engines.spomialign(job.sections, fit="warp")
            bad = out.where(lambda p: p.summary["displacement_mm"]["max"] > 3)
            job.write(out.select(exclude=bad))
            redo = engines.spomialign(bad.sections, fit="warp", max_match_shift_um=1500)
        """
        return Proposals(tuple(proposal for proposal in self.items if keep(proposal)))

    @property
    def sections(self) -> list[Section]:
        """The sections of the proposals, each once and as it stands now, in the order they
        first appear: what an engine call takes to fit them again."""
        held: dict[str, Section] = {}
        for proposal in self.items:
            if proposal.id not in held:
                held[proposal.id] = proposal.section
        return list(held.values())

    @property
    def by_section(self) -> dict[str, Proposals]:
        """The batch split by section, in the order the sections first appear."""
        names = list(dict.fromkeys(proposal.id for proposal in self.items))
        return {name: self.for_section(name) for name in names}

    def best_per_section(self, score: Callable[[Proposal], float]) -> Proposals:
        """One proposal per section: the one *score* rates highest. A score ranks
        candidates to look at; the picture of each decides what is written
        (``proposal.picture()``, ``job.pictures.sheet``).
        """
        return Proposals(
            tuple(max(held, key=score) for held in self.by_section.values() if len(held))
        )

    def pictures(self) -> list[object]:
        """Each proposal's picture, not saved (``job.pictures.sheet`` tiles
        them, ``job.pictures.show`` saves them)."""
        return [proposal.picture() for proposal in self.items]
