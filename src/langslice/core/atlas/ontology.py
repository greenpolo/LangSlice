"""The atlas's region hierarchy as arrays: parents, children, depths, colours,
and which regions the annotation volume holds."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

from langslice.core.atlas.tree import path, structure_table

NO_COLOUR: tuple[int, int, int] = (128, 128, 128)


@dataclass(frozen=True, eq=False)
class Ontology:
    """The hierarchy of one atlas (:func:`ontology_of`).

    Attributes
    ----------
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

    def with_descendants(self, ids: Iterable[int]) -> np.ndarray:
        """Sorted ``int64`` ids of *ids* and everything below them."""
        roots = [int(sid) for sid in ids]
        held = set(roots)
        for sid in roots:
            held.update(self.descendants(sid))
        return np.array(sorted(held), dtype=np.int64)

    @cached_property
    def referenced(self) -> frozenset[int]:
        """The regions with voxels in the annotation volume, or with a
        descendant that has some: at a coarser resolution a small region can
        have none, so this belongs to the atlas at its resolution."""
        from langslice.core.atlas.disk_cache import cached_volume, unique_values

        voxels = cached_volume(
            self.atlas,
            "referenced_ids",
            lambda: unique_values(self.atlas.annotation).astype(np.int64),
        )
        held = {int(sid) for sid in np.asarray(voxels).tolist() if int(sid) in self}
        for sid in list(held):
            held.update(self.ancestors(sid))
        return frozenset(held)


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
