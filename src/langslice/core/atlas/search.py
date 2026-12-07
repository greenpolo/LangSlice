"""Text lookup in the atlas region hierarchy, for the agent's `grep_atlas` tool."""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping
from typing import Any, cast

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.sampling import ANNOTATION
from langslice.core.atlas.tree import ancestry, descendants, path
from langslice.core.space import Plane

GREP_ATLAS_LIMIT = 40


def plane_structure_ids(
    state: Any,
    ctx: Any,
    position_mm: float,
    angles: tuple[float, float],
) -> set[int]:
    """Annotation ids present in the atlas plane at a placement and *angles*
    (``(pitch, yaw)``: the section's own)."""
    pitch, yaw = angles
    labels = AtlasPlanes.at(ctx.atlas, cast(Plane, state.plane), position_mm, pitch, yaw).sample(
        ANNOTATION
    )
    return {int(v) for v in np.unique(labels)}


def grep_structures(
    entries: Iterable[Mapping[str, Any]],
    query: str,
    present: set[int] | None = None,
    *,
    limit: int = GREP_ATLAS_LIMIT,
) -> tuple[list[dict[str, Any]], int]:
    """Rows for the regions matching *query*, and the total match count.

    Matches are a numeric id, an exact acronym, an acronym substring, a name
    starting with the query, then any name substring (case-insensitive), in
    that order and by ontology depth within each. *present* is the set of
    annotation ids in a section's atlas plane; a region counts as in the
    section when it or any descendant is in it.
    """
    structures = {int(e["id"]): e for e in entries}
    acronym = {sid: str(e["acronym"]) for sid, e in structures.items()}
    below = descendants(structures)

    needle = query.strip().lower()
    ranked: list[tuple[int, int, int]] = []
    for sid, e in structures.items():
        name = str(e["name"]).lower()
        short = acronym[sid].lower()
        if needle.isdigit() and int(needle) == sid:
            tier = 0
        elif short == needle:
            tier = 1
        elif needle in short:
            tier = 2
        elif name.startswith(needle):
            tier = 3
        elif needle in name:
            tier = 4
        else:
            continue
        ranked.append((tier, len(path(e)), sid))
    ranked.sort()

    rows: list[dict[str, Any]] = []
    for _, _, sid in ranked[:limit]:
        e = structures[sid]
        row: dict[str, Any] = {
            "acronym": acronym[sid],
            "id": sid,
            "name": str(e["name"]),
            "ancestry": [acronym.get(a, str(a)) for a in ancestry(e)],
            "n_descendants": len(below.get(sid, [])),
        }
        if present is not None:
            row["in_section"] = sid in present or any(d in present for d in below.get(sid, []))
        rows.append(row)
    return rows, len(ranked)


def suggest_structures(
    entries: Iterable[Mapping[str, Any]],
    query: str,
    *,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Closest structures to *query* when an exact lookup missed.

    Tries :func:`grep_structures` first (substring/prefix match on acronyms
    and names), then fuzzy matches on acronyms and full names via
    :func:`difflib.get_close_matches`, and finally a 2-character prefix
    fallback for terse acronyms.
    """
    materialized = list(entries)
    rows, _total = grep_structures(materialized, query, limit=limit)
    if rows:
        return rows
    needle = query.strip().lower()
    if not needle:
        return []
    structures = {int(e["id"]): e for e in materialized}
    by_acronym: dict[str, list[int]] = {}
    by_name: dict[str, list[int]] = {}
    for sid, entry in structures.items():
        by_acronym.setdefault(str(entry["acronym"]).lower(), []).append(sid)
        by_name.setdefault(str(entry["name"]).lower(), []).append(sid)
    seen: list[int] = []
    seen_set: set[int] = set()

    def _add(sid: int) -> None:
        if sid not in seen_set and len(seen) < limit:
            seen_set.add(sid)
            seen.append(sid)

    for match in difflib.get_close_matches(needle, list(by_acronym), n=limit, cutoff=0.45):
        for sid in by_acronym[match]:
            _add(sid)
    for match in difflib.get_close_matches(needle, list(by_name), n=limit, cutoff=0.45):
        for sid in by_name[match]:
            _add(sid)
    if len(seen) < limit and len(needle) >= 2:
        prefix_rows, _ = grep_structures(materialized, needle[:2], limit=limit)
        for row in prefix_rows:
            _add(int(row["id"]))
    return [
        {
            "acronym": str(structures[sid]["acronym"]),
            "id": sid,
            "name": str(structures[sid]["name"]),
        }
        for sid in seen
    ]
