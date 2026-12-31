"""The atlas's region hierarchy (:class:`Ontology`): parents, children, depths, names and
colours by region id, each label's ancestor at one depth, and search by name.

BrainGlobe's ``atlas.structures`` holds one record per region: ``id``, ``acronym``, ``name``,
``rgb_triplet`` and ``structure_id_path`` (root first, the region itself last). Records are
read in place, never copied: a copy reads every key, which loads the lazy ``mesh``.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np

NO_COLOUR: tuple[int, int, int] = (128, 128, 128)
OVERLAY_DEPTH = 6
FOUND_LIMIT = 40
CLOSE_MATCH_CUTOFF = 0.45


def structure_table(atlas: Any) -> dict[int, Any]:
    """``{id: record}`` for every region the atlas lists; empty when it has none."""
    structures = getattr(atlas, "structures", None)
    if not structures:
        return {}
    records = structures.values() if hasattr(structures, "values") else structures
    return {int(record["id"]): record for record in records}


@dataclass(frozen=True, eq=False)
class Ontology:
    """The hierarchy of one atlas (:func:`ontology_of`).

    Attributes
    ----------
    parent
        Each region's parent id; the root's is 0.
    depth
        Each region's depth; the root is 0.
    order
        Every region id, shallowest first, by id within a depth.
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
        parent: dict[int, int] = {}
        depth: dict[int, int] = {}
        acronym: dict[int, str] = {}
        name: dict[int, str] = {}
        colour: dict[int, tuple[int, int, int]] = {}
        children: dict[int, list[int]] = {}
        for sid, record in structure_table(atlas).items():
            route = [int(v) for v in record.get("structure_id_path") or ()] or [sid]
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
        order = tuple(sorted(parent, key=lambda sid: (depth[sid], sid)))
        held = {sid: tuple(below) for sid, below in children.items()}
        return cls(atlas, parent, depth, acronym, name, colour, order, held)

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

    def at_depth(self, labels: np.ndarray, depth: int) -> np.ndarray:
        """*labels* (region ids, any shape) with every id deeper than *depth* (the root is 0)
        replaced by its ancestor there, and every other id kept. Same shape and dtype.
        ``ValueError`` for a depth that is not a whole number, 0 or more."""
        if isinstance(depth, bool) or int(depth) != depth or depth < 0:
            raise ValueError(f"depth must be a whole number, 0 or more; got {depth!r}")
        labels = np.asarray(labels)
        ids = np.array(sorted(sid for sid in self.parent if sid), dtype=np.int64)
        if ids.size == 0:
            return labels.copy()
        routes = [(*reversed(self.ancestors(int(sid))), int(sid)) for sid in ids]
        above = np.array([route[min(int(depth), len(route) - 1)] for route in routes])
        index = np.clip(np.searchsorted(ids, labels), 0, ids.size - 1)
        return np.where(ids[index] == labels, above[index], labels).astype(labels.dtype)

    def find(self, text: str, limit: int = FOUND_LIMIT) -> tuple[int, ...]:
        """The ids whose id, acronym or name matches *text* (any case), at most *limit*:
        the id, an exact acronym, part of an acronym, the start of a name, then any part of
        a name, shallowest first within each."""
        needle = text.strip().lower()
        ranked: list[tuple[int, int, int]] = []
        for sid in self.parent:
            short, full = self.acronym[sid].lower(), self.name[sid].lower()
            if needle.isdigit() and int(needle) == sid:
                tier = 0
            elif short == needle:
                tier = 1
            elif needle in short:
                tier = 2
            elif full.startswith(needle):
                tier = 3
            elif needle in full:
                tier = 4
            else:
                continue
            ranked.append((tier, self.depth[sid], sid))
        return tuple(sid for _tier, _depth, sid in sorted(ranked)[:limit])

    def suggest(self, text: str, limit: int = 5) -> tuple[int, ...]:
        """The regions closest to *text* when no region is named so: :meth:`find`'s, else
        the acronyms and names :func:`difflib.get_close_matches` finds."""
        found = self.find(text, limit)
        needle = text.strip().lower()
        if found or not needle:
            return found
        words: dict[str, int] = {}
        for sid in self.parent:
            words.setdefault(self.acronym[sid].lower(), sid)
            words.setdefault(self.name[sid].lower(), sid)
        close = difflib.get_close_matches(needle, list(words), n=limit, cutoff=CLOSE_MATCH_CUTOFF)
        return tuple(dict.fromkeys(words[word] for word in close))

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
