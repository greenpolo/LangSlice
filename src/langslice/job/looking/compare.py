"""A brain's sections as they stand against an earlier snapshot of them, drawn for a blind
comparison: the fresh-eyes review's A/B test (:class:`~langslice.job.project.ProjectReview`).

A snapshot is the job's state saved to a file before a change. Each section whose placement or
registration differs from it is drawn twice, the same way (the ``look`` overlay, captions cut
off), once as it stands and once as the snapshot held it, as A and B in an order chosen at
random, so a judge shown the two files cannot tell which is the change.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures import look as looks
from langslice.core.pictures.options import Look
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.folder.records import SNAPSHOT, review_dir
from langslice.job.stack_files import stack_from_json, stack_to_json
from langslice.runtime.files import write_json_atomic

if TYPE_CHECKING:
    from PIL import Image

    from langslice.core.jsonable import JsonObject
    from langslice.core.stack.section import SectionRecord
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job

PAIRS = "pairs"
PLACEMENT_KEYS = (
    "position_mm",
    "position_source",
    "cutting_angles_deg",
    "flip",
    "rotation_deg",
    "transform",
    "deformation",
)


@dataclass(frozen=True)
class Pair:
    """One section drawn twice: the files ``a`` and ``b``, and which of them is the section as
    it stands (``now``)."""

    section: str
    a: Path
    b: Path
    now: str


@dataclass(frozen=True)
class Compared:
    """The pairs drawn, the sections that are as the snapshot held them, and those that could
    not be drawn, with why."""

    pairs: list[Pair] = field(default_factory=list[Pair])
    same: list[str] = field(default_factory=list[str])
    failed: dict[str, str] = field(default_factory=dict[str, str])


def save_snapshot(job: Job) -> Path:
    """Save the job's state as it stands to a new file in ``scratch/review/``; its path."""
    folder = review_dir(job.layout)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = folder / f"{SNAPSHOT}-{stamp}.json"
    serial = 1
    while path.exists():
        serial += 1
        path = folder / f"{SNAPSHOT}-{stamp}-{serial}.json"
    write_json_atomic(path, stack_to_json(job.state))
    return path


def read_snapshot(path: str | Path) -> Stack:
    """The stack a snapshot file holds; ``NOT_FOUND`` or ``BAD_ARGUMENT`` when it holds none."""
    where = Path(path)
    try:
        data = json.loads(where.read_text(encoding="utf-8"))
        return stack_from_json(cast("JsonObject", data))
    except FileNotFoundError:
        raise RefusedError(RefusalCode.NOT_FOUND, f"No snapshot file {where}.") from None
    except (OSError, ValueError, TypeError) as exc:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, f"{where} is not a snapshot of this job: {exc}"
        ) from None


def placement(record: SectionRecord) -> JsonObject:
    """What the comparison and the put-back cover of a section: its position, cutting angles,
    orientation, transform and deformation."""
    return record.fields_json(PLACEMENT_KEYS)


def changed_sections(job: Job, snapshot: Stack) -> tuple[list[str], list[str]]:
    """``(changed, same)``: the job's sections whose placement differs from *snapshot*'s, and
    those it holds as the snapshot did, in stack order."""
    changed: list[str] = []
    same: list[str] = []
    for record in job.state.in_order():
        before = snapshot.by_id(record.id)
        if before is None:
            continue
        (same if placement(before) == placement(record) else changed).append(record.id)
    return changed, same


def blind_pairs(
    job: Job,
    workspace: Workspace,
    snapshot_path: str | Path,
    *,
    order: random.Random | None = None,
) -> Compared:
    """Draw each section that changed since the snapshot at *snapshot_path* as it stands and as
    the snapshot held it, saved beside the snapshot as ``<section>-A.png`` and ``-B.png`` in a
    folder of its own (``pairs-<stamp>``), the order of each pair drawn from *order*. Nothing is
    written to the job's state or its pictures."""
    snapshot = read_snapshot(snapshot_path)
    changed, same = changed_sections(job, snapshot)
    order = order or random.SystemRandom()
    folder = _pairs_folder(Path(snapshot_path))
    pairs: list[Pair] = []
    failed: dict[str, str] = {}
    for section in changed:
        try:
            now = _drawn(job, workspace, job.state, section)
            before = _drawn(job, workspace, snapshot, section)
        except RefusedError as refusal:
            failed[section] = refusal.message
            continue
        except IMAGE_FAILURES as exc:
            failed[section] = f"{type(exc).__name__}: {exc}"
            continue
        first_is_now = order.random() < 0.5
        a, b = (now, before) if first_is_now else (before, now)
        stem = Path(section).stem
        pair = Pair(
            section,
            folder / f"{stem}-A.png",
            folder / f"{stem}-B.png",
            "A" if first_is_now else "B",
        )
        folder.mkdir(parents=True, exist_ok=True)
        a.save(pair.a)
        b.save(pair.b)
        pairs.append(pair)
    return Compared(pairs=pairs, same=same, failed=failed)


def _pairs_folder(snapshot: Path) -> Path:
    base = snapshot.with_name(snapshot.stem.replace(SNAPSHOT, PAIRS, 1))
    folder = base
    serial = 1
    while folder.exists():
        serial += 1
        folder = base.with_name(f"{base.name}-{serial}")
    return folder


def _drawn(job: Job, workspace: Workspace, state: Stack, section: str) -> Image.Image:
    """The ``look`` overlay of *section* under *state*, its caption cut off."""
    request = Look(mode="overlay", sections=(section,))
    picture = looks.look(workspace, state, request, store=job.deformations)[0]
    shown = (picture.recipe or {}).get("shown")
    if isinstance(shown, list | tuple) and len(shown) == 2:
        width, height = (int(v) for v in cast("list[int]", shown))
        return picture.image.crop((0, 0, width, height))
    return picture.image
