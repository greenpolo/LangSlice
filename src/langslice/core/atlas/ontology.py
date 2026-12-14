"""The atlas's region hierarchy as arrays: parents, children, depths, colours,
which regions the annotation volume holds, and named partitions.

:class:`Ontology` is built once per atlas from BrainGlobe's structure records
(each record's ``structure_id_path``, root first) and answers every walk a
:class:`langslice.core.atlas.regions.RegionSet` makes without scanning the
records again. Nothing in it changes after it is built: there is no selection
and no blacklist to set, so the same question always has the same answer.

Two reductions are written here from their definitions:

* the minimum tree cover of a set of regions: while some region's children are
  all in the set, put that region in their place;
* the partition of label ids by a set: each id goes to the first region of the
  set on its path to the root (itself included), or to 0.

Partitions an atlas publishes as data (Allen's major divisions and summary
structures, and the same for the Kim and SilvaLab mouse atlases) are read from
``partitions/<atlas name>/<partition>.tsv`` (see ``partitions/NOTICE``).
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from langslice.core.atlas.tree import path, structure_table
from langslice.core.refusal import RefusalCode, RefusedError

PARTITIONS = Path(__file__).with_name("partitions")
PARTITION_NAMES: tuple[str, ...] = ("major_divisions", "summary_structures")
NO_COLOUR: tuple[int, int, int] = (128, 128, 128)


@dataclass(frozen=True, eq=False)
class Ontology:
    """The hierarchy of one atlas (:func:`ontology_of`).

    Attributes
    ----------
    atlas
        The BrainGlobe atlas it describes.
    parent
        Each region's parent id; the root's is 0.
    depth
        Each region's depth; the root is 0.
    """

    atlas: Any
    parent: Mapping[int, int]
    depth: Mapping[int, int]
    acronym: Mapping[int, str]
    name: Mapping[int, str]
    colour: Mapping[int, tuple[int, int, int]]
    order: tuple[int, ...]
    _children: dict[int, tuple[int, ...]] = field(repr=False)

    @classmethod
    def build(cls, atlas: Any) -> Ontology:
        """The hierarchy of *atlas*, read from its structure records once."""
        table = structure_table(atlas)
        parent: dict[int, int] = {}
        depth: dict[int, int] = {}
        acronym: dict[int, str] = {}
        name: dict[int, str] = {}
        colour: dict[int, tuple[int, int, int]] = {}
        children: dict[int, list[int]] = {}
        for sid, record in table.items():
            route = path(record) or [sid]
            parent[sid] = route[-2] if len(route) > 1 else 0
            depth[sid] = len(route) - 1
            acronym[sid] = str(record.get("acronym", sid))
            name[sid] = str(record.get("name", acronym[sid]))
            rgb = record.get("rgb_triplet")
            colour[sid] = (
                (int(rgb[0]), int(rgb[1]), int(rgb[2]))
                if rgb is not None and len(rgb) == 3
                else NO_COLOUR
            )
            if parent[sid]:
                children.setdefault(parent[sid], []).append(sid)
        order = tuple(sorted(table, key=lambda sid: (depth[sid], sid)))
        return cls(
            atlas,
            parent,
            depth,
            acronym,
            name,
            colour,
            order,
            {sid: tuple(below) for sid, below in children.items()},
        )

    def __contains__(self, sid: object) -> bool:
        return isinstance(sid, (int, np.integer)) and int(sid) in self.parent

    def children(self, sid: int) -> tuple[int, ...]:
        """The regions directly below *sid*."""
        return self._children.get(int(sid), ())

    def descendants(self, sid: int) -> tuple[int, ...]:
        """Every region below *sid*, nearest first."""
        found: list[int] = []
        frontier = list(self.children(sid))
        while frontier:
            found.extend(frontier)
            frontier = [child for region in frontier for child in self.children(region)]
        return tuple(found)

    def ancestors(self, sid: int) -> tuple[int, ...]:
        """The regions above *sid*, its parent first, the root last."""
        found: list[int] = []
        up = self.parent.get(int(sid), 0)
        while up:
            found.append(up)
            up = self.parent.get(up, 0)
        return tuple(found)

    def leaves(self, sid: int) -> tuple[int, ...]:
        """The regions below *sid* (itself when it has none) that have no children."""
        if not self.children(sid):
            return (int(sid),)
        return tuple(region for region in self.descendants(sid) if not self.children(region))

    def at_depth(self, sid: int, depth: int) -> tuple[int, ...]:
        """The regions at *depth* within *sid*'s subtree, or its ancestor at
        *depth* when *sid* lies deeper."""
        own = self.depth[int(sid)]
        if own == depth:
            return (int(sid),)
        if own > depth:
            return tuple(up for up in self.ancestors(sid) if self.depth[up] == depth)
        return tuple(region for region in self.descendants(sid) if self.depth[region] == depth)

    def with_descendants(self, ids: Iterable[int]) -> np.ndarray:
        """Sorted ``int64`` ids of *ids* and everything below them."""
        roots = [int(sid) for sid in ids]
        held = set(roots)
        for sid in roots:
            held.update(self.descendants(sid))
        return np.array(sorted(held), dtype=np.int64)

    def cover(self, ids: Iterable[int]) -> tuple[int, ...]:
        """The minimum tree cover of *ids*: while every child of some region is
        in the set, that region takes their place. Regions already inside
        another member stay, as given."""
        held = {int(sid) for sid in ids if int(sid) in self}
        changed = True
        while changed:
            changed = False
            for up in sorted({self.parent[sid] for sid in held if self.parent[sid]}):
                below = self.children(up)
                if below and all(child in held for child in below):
                    held.difference_update(below)
                    held.add(up)
                    changed = True
        return tuple(sid for sid in self.order if sid in held)

    def partition_of(self, members: Iterable[int], labels: np.ndarray) -> np.ndarray:
        """Each label id of *labels* (any shape) replaced by the first of
        *members* on its path to the root, itself included; 0 where none is."""
        wanted = {int(sid) for sid in members}
        values = np.asarray(labels)
        unique, inverse = np.unique(values, return_inverse=True)
        mapped = np.zeros(len(unique), dtype=np.int64)
        for k, label in enumerate(unique.tolist()):
            sid = int(label)
            if sid in wanted:
                mapped[k] = sid
                continue
            mapped[k] = next((up for up in self.ancestors(sid) if up in wanted), 0)
        return mapped[inverse].reshape(values.shape)

    @cached_property
    def referenced(self) -> frozenset[int]:
        """The regions with voxels in the annotation volume, or with a
        descendant that has some: at a coarser resolution a small region can
        have none, so this belongs to the atlas at its resolution."""
        from langslice.core.atlas.disk_cache import cached_volume

        voxels = cached_volume(
            self.atlas,
            "referenced_ids",
            lambda: np.unique(np.asarray(self.atlas.annotation)).astype(np.int64),
        )
        held = {int(sid) for sid in np.asarray(voxels).tolist() if int(sid) in self}
        for sid in list(held):
            held.update(self.ancestors(sid))
        return frozenset(held)

    def partition(self, partition: str) -> tuple[int, ...]:
        """The regions of a named partition the atlas publishes
        (:data:`PARTITION_NAMES`); ``NOT_FOUND`` naming the atlases that have
        one when this atlas does not."""
        atlas_name = str(getattr(self.atlas, "atlas_name", ""))
        if partition not in PARTITION_NAMES:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"No partition {partition!r}: the partitions are {', '.join(PARTITION_NAMES)}.",
            )
        table = PARTITIONS / atlas_name / f"{partition}.tsv"
        if not table.is_file():
            have = sorted(folder.name for folder in PARTITIONS.iterdir() if folder.is_dir())
            raise RefusedError(
                RefusalCode.NOT_FOUND,
                f"The atlas {atlas_name or '(unnamed)'} publishes no {partition}; "
                f"the atlases that do: {', '.join(have)}. Use at_depth(...), leaves() or "
                "cover() for a partition of your own.",
                atlases=have,
            )
        with table.open(encoding="utf-8", newline="") as rows:
            listed = [int(row["id"]) for row in csv.DictReader(rows, delimiter="\t")]
        return tuple(sid for sid in listed if sid in self)


_BUILT: WeakKeyDictionary[Any, Ontology] = WeakKeyDictionary()


def ontology_of(atlas: Any) -> Ontology:
    """The hierarchy of *atlas*, built on first use and kept with the atlas."""
    try:
        held = _BUILT.get(atlas)
    except TypeError:
        return Ontology.build(atlas)
    if held is None:
        held = Ontology.build(atlas)
        _BUILT[atlas] = held
    return held
