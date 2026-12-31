"""What every export shares: the stack it reads, what it wrote, and the section pass."""

from __future__ import annotations

import copy
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from langslice.core.maps.section_maps import placement_problem
from langslice.core.refusal import RefusedError
from langslice.core.space import SpacedAtlas, atlas_facts
from langslice.core.stack.record_store import applied
from langslice.runtime import executor
from langslice.runtime.machine import GIB, cpu_cores, free_memory_gib

if TYPE_CHECKING:
    from langslice.core.stack.deformable_record import DeformableRecord
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job

SECTIONS_MEMORY_FRACTION = 0.5
UM_PER_MM = 1000.0
_T = TypeVar("_T")

Progress = Callable[[int, int], None]


def quiet(_done: int, _total: int) -> None:
    """The progress of an export nobody follows."""


@dataclass(frozen=True)
class Skipped:
    """A section left out of an export, and why."""

    id: str
    reason: str


@dataclass(frozen=True)
class ErrorUm:
    """A warp's spline against the deformation, in micrometres: median, 99th percentile, most."""

    median: float
    p99: float
    max: float

    @classmethod
    def of_mm(cls, median_mm: float, p99_mm: float, max_mm: float) -> ErrorUm:
        """The error measured in millimetres, rounded to hundredths of a micrometre."""
        return cls(
            round(median_mm * UM_PER_MM, 2),
            round(p99_mm * UM_PER_MM, 2),
            round(max_mm * UM_PER_MM, 2),
        )


@dataclass(frozen=True)
class AbbaFacts:
    """The sections written with their warp, and each warp's error."""

    warped: list[str]
    warp_error_um: dict[str, ErrorUm]
    kind: Literal["abba"] = "abba"


@dataclass(frozen=True)
class QuPathFacts:
    """The QuPath projects written to, the atlas as ABBA names it, the sections whose warp
    left out their transform file, and each warp's error."""

    projects: list[Path]
    atlas: str
    no_transform: list[Skipped]
    warp_error_um: dict[str, ErrorUm]
    kind: Literal["qupath"] = "qupath"


@dataclass(frozen=True)
class FijiFacts:
    """Each ROI set's image file."""

    images: dict[Path, Path]
    kind: Literal["fiji"] = "fiji"


@dataclass(frozen=True)
class NapariFacts:
    """The file pixels per grid pixel of each section written below its file's resolution."""

    downsample: dict[str, int]
    kind: Literal["napari"] = "napari"


@dataclass(frozen=True)
class DmcFacts:
    """The sections whose deformation the linear-only DMC-BrainMap export leaves out."""

    warps_left_out: list[str]
    kind: Literal["dmc_brainmap"] = "dmc_brainmap"


@dataclass(frozen=True)
class MapsFacts:
    """Whether the maps are on the files' own pixels, and the cell channels left unplaced."""

    full_resolution: bool
    cells_skipped: list[Skipped]
    kind: Literal["maps"] = "maps"


@dataclass(frozen=True)
class ViewerFacts:
    """The tiles written, the layers of borders, and the sections without borders."""

    tiles: int
    layers: list[str]
    unplaced: list[Skipped]
    kind: Literal["viewer"] = "viewer"


Facts = AbbaFacts | QuPathFacts | FijiFacts | NapariFacts | DmcFacts | MapsFacts | ViewerFacts


@dataclass(frozen=True)
class Written:
    """What one export wrote: ``path`` the file or folder its program opens, ``message`` what
    it holds for people, every file, the sections written and skipped, the seconds it took and
    the format's own facts."""

    path: Path
    message: str = ""
    files: list[Path] = field(default_factory=list[Path])
    sections: list[str] = field(default_factory=list[str])
    skipped: list[Skipped] = field(default_factory=list[Skipped])
    seconds: float = 0.0
    facts: Facts | None = None


@dataclass(frozen=True)
class AtlasFacts:
    """The atlas as an export names it."""

    name: str
    version: str | None
    orientation: str
    shape: tuple[int, int, int]
    resolution_um: tuple[float, float, float]

    @classmethod
    def of(cls, atlas: SpacedAtlas) -> AtlasFacts:
        """The facts of a loaded atlas."""
        held: dict[str, Any] = atlas_facts(atlas)
        shape = [int(value) for value in held["shape"]]
        resolution = [float(value) for value in held["resolution_um"]]
        return cls(
            name=str(held["name"]),
            version=held["version"],
            orientation=str(held["orientation"]),
            shape=(shape[0], shape[1], shape[2]),
            resolution_um=(resolution[0], resolution[1], resolution[2]),
        )


@dataclass(frozen=True)
class Placed:
    """The stack one export reads: *state* a copy taken under the job lock; a format that
    writes its sections one by one calls ``progress(done, total)`` before the first and after
    each."""

    job: Job
    workspace: Workspace
    state: Stack
    progress: Progress = quiet

    @property
    def out(self) -> Path:
        """The job's exports folder."""
        return self.job.layout.exports_dir

    def warp(self, section: SectionRecord) -> DeformableRecord | None:
        """The section's applied deformation; ``ValueError`` when the record it names cannot be
        read."""
        try:
            return self.job.deformations.applied_record(self.state, section)
        except RefusedError as exc:
            raise ValueError(exc.message or str(exc)) from exc

    def stored(self, section: SectionRecord) -> str | None:
        """The stored record the section's applied deformation names, None without one."""
        held = applied(self.state, section)
        if held is None:
            return None
        return self.job.layout.relative(self.job.deformations.directory(section.id, held.key))


def placed(job: Job, workspace: Workspace, progress: Progress = quiet) -> Placed:
    """The job's stack as it stands, copied in a write block (after a sync)."""
    with job.writing():
        state = copy.deepcopy(job.state)
    return Placed(job, workspace, state, progress)


def nothing_placed(skipped: Sequence[Skipped] = ()) -> RefusedError:
    """The refusal of a format with no section placed to write; *skipped* says why each was not."""
    return RefusedError(
        "no section has a placement to write; each skipped section's reason is under "
        "skipped: place the section first",
        skipped=[asdict(item) for item in skipped],
    )


def placed_records(
    stack: Placed, sections: Sequence[str] = ()
) -> tuple[list[SectionRecord], list[Skipped]]:
    """The placed sections among *sections* (every one when empty), in stack order, and the
    rest with why; refused when none is placed."""
    chosen = set(sections)
    records: list[SectionRecord] = []
    skipped: list[Skipped] = []
    for record in stack.state.in_order():
        if chosen and record.id not in chosen:
            continue
        problem = placement_problem(stack.state, record)
        if problem is None:
            records.append(record)
        else:
            skipped.append(Skipped(record.id, problem))
    if not records:
        raise nothing_placed(skipped)
    return records, skipped


def sections_cost(section_bytes: int) -> executor.Cost:
    """The cores each section of an export holds while it runs on threads, when the largest
    section holds *section_bytes* of memory: all the cores, shared by as many sections as fit in
    :data:`SECTIONS_MEMORY_FRACTION` of the memory free now."""
    free_gib = free_memory_gib()
    if section_bytes <= 0 or free_gib is None:
        return executor.ONE_CORE
    allowed = free_gib * GIB * SECTIONS_MEMORY_FRACTION
    at_once = max(1, int(allowed // section_bytes))
    return executor.Cost(cpu=max(1, math.ceil(cpu_cores() / at_once)))


def each_section(
    stack: Placed,
    records: Sequence[SectionRecord],
    work: Callable[[SectionRecord], _T],
    cost: executor.Cost = executor.ONE_CORE,
) -> list[_T | Skipped]:
    """*work* on each of *records* side by side on the machine's cores, in their order: what it
    made, or the section skipped with the ``OSError``, ``ValueError`` or refusal it raised.
    ``stack.progress`` hears ``(0, total)`` first and ``(done, total)`` as each one ends."""
    total = len(records)
    lock = threading.Lock()
    finished = [0]
    stack.progress(0, total)

    def one(record: SectionRecord) -> _T | Skipped:
        try:
            return work(record)
        except (OSError, ValueError, RefusedError) as exc:
            return Skipped(record.id, str(exc))
        finally:
            with lock:
                finished[0] += 1
                stack.progress(finished[0], total)

    return executor.map(one, records, cost=cost)


def split(
    records: Sequence[SectionRecord], outcomes: Sequence[_T | Skipped]
) -> tuple[list[tuple[SectionRecord, _T]], list[Skipped]]:
    """:func:`each_section`'s outcomes as the sections done with what each made, and the
    sections skipped."""
    done: list[tuple[SectionRecord, _T]] = []
    skipped: list[Skipped] = []
    for record, outcome in zip(records, outcomes, strict=True):
        if isinstance(outcome, Skipped):
            skipped.append(outcome)
        else:
            done.append((record, outcome))
    return done, skipped
