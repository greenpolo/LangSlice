"""The deformation record folders a write replaces: ``sections/<name>/deformable/<key>``.

A record names its parent, a sibling folder, in its ``record.json``. When a write replaces the
deformation a section held (with another one, or with none), the replaced folder and the
parents it named are deleted, except those the section's deformation now names, directly or as
a parent, and those a review snapshot (``scratch/review/snapshot-*.json``, which ``put-back``
reads) names for that section. Nothing else is deleted: a folder no write replaced stays.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path

from langslice.core.stack.record_store import folder_name
from langslice.core.stack.stack import Stack
from langslice.job.folder.layout import JobLayout

logger = logging.getLogger(__name__)

REVIEW_DIR = "review"
SNAPSHOT = "snapshot"
"""A review snapshot's name begins with this: ``snapshot-<time>.json``."""


def review_dir(layout: JobLayout) -> Path:
    """The folder the fresh-eyes review keeps its snapshots in, ``scratch/review/``."""
    return layout.scratch_dir / REVIEW_DIR


def held_records(layout: JobLayout, state: Stack) -> dict[str, Path]:
    """The record folder each section's deformation names, by section."""
    held: dict[str, Path] = {}
    for section in state.slices:
        deformation = section.deformation
        if deformation is None:
            continue
        folder = _folder(layout, section.id, deformation.record, deformation.key)
        if folder is not None:
            held[section.id] = folder
    return held


def delete_replaced(
    layout: JobLayout, before: Mapping[str, Path], after: Mapping[str, Path]
) -> list[Path]:
    """Delete the record folders *before* named that *after* replaced (see the module text);
    the folders deleted."""
    replaced = {
        section: folder for section, folder in before.items() if after.get(section) != folder
    }
    if not replaced:
        return []
    kept: set[Path] = set()
    for section in replaced:
        if section in after:
            kept |= _chain(after[section])
    for folder in _snapshot_records(layout, set(replaced)):
        kept |= _chain(folder)
    removed: list[Path] = []
    for folder in replaced.values():
        for gone in _chain(folder):
            if gone not in kept and gone.is_dir():
                shutil.rmtree(gone, ignore_errors=True)
                removed.append(gone)
    if removed:
        logger.info(
            "Removed %d replaced deformation record(s): %s",
            len(removed),
            ", ".join(layout.relative(path) for path in removed),
        )
    return removed


def _folder(layout: JobLayout, section: str, record: object, key: object) -> Path | None:
    """The folder a deformation names: its ``record``, else its key's folder."""
    if isinstance(record, str) and record:
        return layout.resolve(record)
    if isinstance(key, str) and key:
        return layout.deformable_dir(section) / folder_name(key)
    return None


def _chain(folder: Path) -> set[Path]:
    """*folder* and every parent its ``record.json`` chain names."""
    chain: set[Path] = set()
    waiting = [folder]
    while waiting:
        held = waiting.pop()
        if held in chain:
            continue
        chain.add(held)
        try:
            meta = json.loads((held / "record.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        parent = meta.get("parent") if isinstance(meta, dict) else None
        if isinstance(parent, str) and parent:
            waiting.append(held.parent / parent)
    return chain


def _snapshot_records(layout: JobLayout, sections: set[str]) -> Iterable[Path]:
    """The record folders the review snapshots name for *sections*."""
    for path in sorted(review_dir(layout).glob(f"{SNAPSHOT}-*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows = data.get("slices") if isinstance(data, dict) else None
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict) or row.get("id") not in sections:
                continue
            deformation = row.get("deformation")
            if not isinstance(deformation, dict):
                continue
            folder = _folder(
                layout, str(row["id"]), deformation.get("record"), deformation.get("key")
            )
            if folder is not None:
                yield folder
