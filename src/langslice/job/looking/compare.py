"""A brain's sections against an earlier snapshot of them, drawn for a blind comparison (the
fresh-eyes review's A/B test, :class:`~langslice.job.project.ProjectReview`): each section whose
placement differs is drawn as it stands and as the snapshot held it, the same way, as A and B in
a random order, so a judge cannot tell which is the change."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures import look as looks
from langslice.core.pictures.requests import OverlayRequest
from langslice.core.refusal import RefusedError
from langslice.core.stack.legacy import anchored
from langslice.job.stack_files import SNAPSHOT, review_dir, snapshot_json, snapshot_stack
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
    """One section drawn twice, as files ``a`` and ``b``; ``now`` is the one as it stands."""

    section: str
    a: Path
    b: Path
    now: Literal["A", "B"]


@dataclass(frozen=True)
class Compared:
    """The pairs drawn, the sections as the snapshot held them, and those not drawn, with why."""

    pairs: list[Pair] = field(default_factory=list[Pair])
    same: list[str] = field(default_factory=list[str])
    failed: dict[str, str] = field(default_factory=dict[str, str])


def _free(folder: Path, stem: str, suffix: str = "") -> Path:
    """``folder/stem+suffix``, or with ``-2``, ``-3``... after *stem* where that is taken."""
    held, serial = folder / f"{stem}{suffix}", 1
    while held.exists():
        serial += 1
        held = folder / f"{stem}-{serial}{suffix}"
    return held


def save_snapshot(job: Job) -> Path:
    """Save the job's state as it stands to a new file in ``scratch/review/``; its path."""
    folder = review_dir(job.layout)
    folder.mkdir(parents=True, exist_ok=True)
    path = _free(folder, f"{SNAPSHOT}-{time.strftime('%Y%m%d-%H%M%S')}", ".json")
    write_json_atomic(path, snapshot_json(job.state))
    return path


def read_snapshot(path: str | Path, job: Job) -> Stack:
    """The stack a snapshot file holds, its six-number transforms read as anchorings; refused
    when there is no such file or it holds none."""
    where = Path(path)
    try:
        snapshot = snapshot_stack(where, job.layout.folder)
        if job.workspace is not None:
            anchored(snapshot, job.workspace)
        return snapshot
    except FileNotFoundError:
        raise RefusedError(f"No snapshot file {where}.") from None
    except (OSError, ValueError, TypeError) as exc:
        raise RefusedError(f"{where} is not a snapshot of this job: {exc}") from None


def placement(record: SectionRecord) -> JsonObject:
    """What the comparison and the put-back cover of a section: its position, cutting angles,
    orientation, transform and deformation."""
    row = record.to_json()
    return {key: row[key] for key in PLACEMENT_KEYS}


def _drawn(job: Job, workspace: Workspace, state: Stack, section: str) -> Image.Image:
    """The ``look`` overlay of *section* under *state*, its caption cut off."""
    picture = looks.look(workspace, state, OverlayRequest(section=section), store=job.deformations)
    if picture.frame is None:
        return picture.image
    return picture.image.crop((0, 0, *picture.frame.size))


def blind_pairs(
    job: Job, workspace: Workspace, snapshot_path: str | Path, *, order: random.Random | None = None
) -> Compared:
    """Draw each section changed since the snapshot at *snapshot_path* as it stands and as the
    snapshot held it, as ``<section>-A.png`` and ``-B.png`` in a ``pairs-<stamp>`` folder beside
    it, each pair's order drawn from *order*. Writes nothing to the job."""
    snapshot = read_snapshot(snapshot_path, job)
    order = order or random.SystemRandom()
    where = Path(snapshot_path)
    folder = _free(where.parent, where.stem.replace(SNAPSHOT, PAIRS, 1))
    compared = Compared()
    for record in job.state.in_order():
        before = snapshot.by_id(record.id)
        if before is None:
            continue
        if placement(before) == placement(record):
            compared.same.append(record.id)
            continue
        try:
            now = _drawn(job, workspace, job.state, record.id)
            old = _drawn(job, workspace, snapshot, record.id)
        except RefusedError as refusal:
            compared.failed[record.id] = refusal.message
            continue
        except IMAGE_FAILURES as exc:
            compared.failed[record.id] = f"{type(exc).__name__}: {exc}"
            continue
        first_is_now = order.random() < 0.5
        stem = Path(record.id).stem
        pair = Pair(
            record.id,
            folder / f"{stem}-A.png",
            folder / f"{stem}-B.png",
            "A" if first_is_now else "B",
        )
        folder.mkdir(parents=True, exist_ok=True)
        (now if first_is_now else old).save(pair.a)
        (old if first_is_now else now).save(pair.b)
        compared.pairs.append(pair)
    return compared
