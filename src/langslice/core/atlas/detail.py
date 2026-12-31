"""How an atlas's regions are drawn on a section: by hemisphere, at a detail level, as rings of
whole steps.

A detail level draws every region as its ancestor at one ontology depth, so the coarse levels
show the brain's divisions and the finest every region. The run viewer and the window's Review
tab store a ring as its first point and then each point's step from the one before, in whole
units of :data:`RING_UNIT_PX` display pixels (a ring of small integers deflates to about a
quarter of its decimal coordinates). An export names a hemisphere as QuPath and ABBA do,
``Left`` or ``Right`` (:data:`SIDE_NAMES`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from langslice.core.atlas.ontology import Ontology
from langslice.core.atlas.regions import Hemisphere

SIDE_NAMES: dict[Hemisphere, str] = {"left": "Left", "right": "Right"}
RING_UNIT_PX = 0.25


@dataclass(frozen=True)
class DetailLevel:
    """A detail level: every region drawn as its ancestor at ontology ``depth`` (the regions
    themselves when ``depth`` is None)."""

    key: str
    label: str
    depth: int | None


@dataclass(frozen=True)
class DetailWords:
    """The detail levels' names, coarse to fine, and the most levels kept."""

    coarse: tuple[str, ...] = (
        "Brain divisions",
        "Major divisions",
        "Divisions",
        "Areas",
        "Subareas",
    )
    finest: str = "All regions"
    most: int = 6


DETAIL_WORDS = DetailWords()


def at_depth(ontology: Ontology, sid: int, depth: int | None) -> int:
    """*sid* drawn at *depth*: itself when it lies no deeper, else its ancestor there; 0 for
    an id the ontology does not hold."""
    if sid not in ontology:
        return 0
    if depth is None or ontology.depth[sid] <= depth:
        return sid
    for up in ontology.ancestors(sid):
        if ontology.depth[up] == depth:
            return up
    return sid


def _same_partition(coarse: Sequence[int], fine: Sequence[int]) -> bool:
    pairs = set(zip(coarse, fine, strict=True))
    return len(pairs) == len(set(coarse)) == len(set(fine))


def detail_levels(ontology: Ontology) -> list[DetailLevel]:
    """The detail levels of the atlas, coarse to fine, ending with every region: each depth
    whose drawing of the atlas's annotated ids differs from the next finer level kept, the
    root's left out (every level draws the brain's outline), at most :data:`DETAIL_WORDS`
    ``most`` spread from the coarsest to the finest."""
    ids = sorted(int(sid) for sid in ontology.referenced if int(sid) in ontology)
    if not ids:
        ids = sorted(int(sid) for sid in ontology.order)
    finer = [at_depth(ontology, sid, None) for sid in ids]
    deepest = max((ontology.depth[sid] for sid in ids), default=0)
    depths: list[int] = []
    for depth in range(deepest - 1, 0, -1):
        drawn = [at_depth(ontology, sid, depth) for sid in ids]
        if not _same_partition(drawn, finer):
            depths.append(depth)
            finer = drawn
    depths.reverse()
    room = DETAIL_WORDS.most - 1
    if len(depths) > room:
        picks = np.unique(np.rint(np.linspace(0, len(depths) - 1, room)).astype(int))
        depths = [depths[int(index)] for index in picks]
    levels = [
        DetailLevel(f"d{depth}", DETAIL_WORDS.coarse[index], depth)
        for index, depth in enumerate(depths)
    ]
    return [*levels, DetailLevel("leaf", DETAIL_WORDS.finest, None)]


RegionRow = tuple[str, str, list[int], int, int]


def region_table(ontology: Ontology, drawn: Iterable[int]) -> dict[str, RegionRow]:
    """Every id drawn and every region above it, by id: acronym, name, colour, parent id and
    depth, as a run viewer's ``run.json`` lists them."""
    held: set[int] = set()
    for sid in drawn:
        held.add(sid)
        held.update(ontology.ancestors(sid))
    return {
        str(sid): (
            ontology.acronym[sid],
            ontology.name[sid],
            list(ontology.colour[sid]),
            int(ontology.parent.get(sid, 0)),
            int(ontology.depth[sid]),
        )
        for sid in sorted(held)
    }
