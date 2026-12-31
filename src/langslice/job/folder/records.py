"""The deformation record folders a write replaces: ``sections/<name>/deformable/<key>``.

A section's deformation names the record folders it is made of (``records``: its own first,
then those it was composed on). When a write replaces the deformation a section held (with
another one, or with none), the folders it named are deleted, except those the section's
deformation now names and those a review snapshot (``scratch/review/snapshot-*.json``, which
``put-back`` reads) names for that section. Nothing else is deleted: a folder no write
replaced stays.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Mapping
from pathlib import Path

from langslice.core.stack.stack import Stack
from langslice.job.folder.layout import JobLayout
from langslice.job.stack_files import snapshot_stack

logger = logging.getLogger(__name__)

REVIEW_DIR = "review"
SNAPSHOT = "snapshot"
"""A review snapshot's name begins with this: ``snapshot-<time>.json``."""

Held = Mapping[str, tuple[str, ...]]


def review_dir(layout: JobLayout) -> Path:
    """The folder the fresh-eyes review keeps its snapshots in, ``scratch/review/``."""
    return layout.scratch_dir / REVIEW_DIR


def held_records(state: Stack) -> dict[str, tuple[str, ...]]:
    """The record folders each section's deformation names, by section."""
    return {
        section.id: section.deformation.records
        for section in state.slices
        if section.deformation is not None
    }


def delete_replaced(layout: JobLayout, before: Held, after: Held) -> list[Path]:
    """Delete the record folders *before* named that *after* replaced (see the module text);
    the folders deleted."""
    replaced = {section: names for section, names in before.items() if after.get(section) != names}
    if not replaced:
        return []
    kept = _snapshot_records(layout, set(replaced))
    removed: list[Path] = []
    for section, names in replaced.items():
        keep = {*after.get(section, ()), *kept.get(section, ())}
        for name in names:
            folder = layout.deformable_dir(section) / name
            if name not in keep and folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)
                removed.append(folder)
    if removed:
        logger.info(
            "Removed %d replaced deformation record(s): %s",
            len(removed),
            ", ".join(layout.relative(path) for path in removed),
        )
    return removed


def _snapshot_records(layout: JobLayout, sections: set[str]) -> dict[str, set[str]]:
    """The record folders the review snapshots name for *sections*."""
    named: dict[str, set[str]] = {}
    for path in sorted(review_dir(layout).glob(f"{SNAPSHOT}-*.json")):
        try:
            state = snapshot_stack(path, layout.folder)
        except (OSError, ValueError):
            continue
        for section, names in held_records(state).items():
            if section in sections:
                named.setdefault(section, set()).update(names)
    return named
