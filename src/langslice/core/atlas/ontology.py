"""The atlas's region hierarchy (:class:`Ontology`): parents, children, depths, names and
colours by region id, each label's ancestor at one depth, and search by name."""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas, Structure

NO_COLOUR: tuple[int, int, int] = (128, 128, 128)
OVERLAY_DEPTH = 6
FOUND_LIMIT = 40
CLOSE_MATCH_CUTOFF = 0.45


def structure_table(atlas: BrainAtlas) -> dict[int, Structure]:
    """``{id: record}`` for every region the atlas lists."""
    return atlas.structures


@dataclass(frozen=True, eq=False)
class Ontology:
    """The hierarchy of one atlas: each region's ``parent`` (the root's is 0), ``depth`` (the
    root's is 0), ``acronym``, ``name`` and ``colour``, and every id shallowest first (``order``).
    """

    atlas: BrainAtlas
    parent: Mapping[int, int]
    depth: Mapping[int, int]
    acronym: Mapping[int, str]
    name: Mapping[int, str]
    colour: Mapping[int, tuple[int, int, int]]
    order: tuple[int, ...]
    _children: dict[int, tuple[int, ...]] = field(repr=False)

    @classmethod
    def build(cls, atlas: BrainAtlas) -> Ontology:
        """The hierarchy of *atlas*, read from its structure records once."""
        parent: dict[int, int] = {}
        depth: dict[int, int] = {}
        acronym: dict[int, str] = {}
        name: dict[int, str] = {}
        colour: dict[int, tuple[int, int, int]] = {}
        children: dict[int, list[int]] = {}
        for sid, record in atlas.structures.items():
            route = [int(v) for v in record["structure_id_path"]] or [sid]
            parent[sid] = route[-2] if len(route) > 1 else 0
            depth[sid] = len(route) - 1
            acronym[sid], name[sid] = str(record["acronym"]), str(record["name"])
            rgb = record["rgb_triplet"]
            colour[sid] = (int(rgb[0]), int(rgb[1]), int(rgb[2])) if len(rgb) == 3 else NO_COLOUR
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
        """The regions with voxels in the annotation volume, or a descendant with some (kept in
        the atlas cache)."""
        annotation = self.atlas.annotation
        voxels = self.atlas.volume("referenced_ids", lambda: np.unique(annotation).astype(np.int64))
        held = {int(sid) for sid in voxels.tolist() if int(sid) in self}
        for sid in list(held):
            held.update(self.ancestors(sid))
        return frozenset(held)


def ontology_of(atlas: BrainAtlas) -> Ontology:
    """The hierarchy of *atlas*, built once."""
    return atlas.ontology
