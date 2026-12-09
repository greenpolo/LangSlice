"""Atlas regions by name: which ids they hold, and which side of them.

A region entry, anywhere a tool or a script takes regions, is an acronym or an
id, descendants included, optionally with a side: ``"X"`` is both
hemispheres, ``"X:left"`` and ``"X:right"`` one of them. :class:`Regions`
resolves entries against an atlas once and answers what every caller asks: the
ids, the pixels of a label map they cover, their rows of a lookup table.

Two kinds of side:

* ``left`` and ``right`` are the ANIMAL'S hemispheres. They come from the
  atlas alone (:meth:`langslice.core.atlas.planes.AtlasPlanes.left_hemisphere`),
  so they mean the same on every plane, on every picture, however a section
  is turned or mirrored, and need no section at all. Damage is often
  one-sided (cortex torn off one hemisphere, a brain cut down the midline),
  and excluding a region by name alone also drops the side that is present.
* ``shown_left``, ``shown_right``, ``shown_top`` and ``shown_bottom`` are
  halves of a PICTURE of a placed section: the oriented section render
  (rotation and flip applied) that ``look`` and the fits' pictures show. The
  linear placement (native plane to section pixels) carries the atlas's
  medio-lateral direction into the section frame. When the midline is closer
  to vertical there, the halves are ``shown_left`` and ``shown_right`` (the
  half toward smaller section x is the left); when it is closer to
  horizontal, as on a section turned a quarter against its atlas plane, they
  are ``shown_top`` and ``shown_bottom``. A mirrored placement thus swaps the
  halves, as it swaps the tissue. Naming the pair the picture does not have,
  and a midline at 45 degrees (within :data:`DIAGONAL_TOLERANCE`), are
  refused with ``PRECONDITION``; the message names the pair to use.

A sagittal plane lies within one hemisphere: every side is refused there.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from langslice.core.atlas.planes import HEMISPHERES, LEFT, AtlasPlanes
from langslice.core.atlas.search import suggest_structures
from langslice.core.atlas.tree import structure_table, with_descendants
from langslice.core.refusal import RefusalCode, Refused
from langslice.core.space import atlas_space_context

SHOWN_LEFT_RIGHT: tuple[str, str] = ("shown_left", "shown_right")
SHOWN_TOP_BOTTOM: tuple[str, str] = ("shown_top", "shown_bottom")
SIDES: tuple[str, ...] = (*HEMISPHERES, *SHOWN_LEFT_RIGHT, *SHOWN_TOP_BOTTOM)
UNSIDED_PLANE = "sagittal"
DIAGONAL_TOLERANCE = 1e-6
SEPARATOR = ":"
VENTRICLE_ACRONYMS = ("VS",)


def split_side(entry: str | int) -> tuple[str, str | None]:
    """``(region, side or None)`` of one entry; ``ValueError`` for an unknown side."""
    text = str(entry).strip()
    if SEPARATOR not in text:
        return text, None
    region, _, side = text.rpartition(SEPARATOR)
    side = side.strip().lower()
    if side not in SIDES:
        raise ValueError(f"Unknown side {side!r} in {text!r}: use {' or '.join(SIDES)}")
    return region.strip(), side


def has_sides(entries: Any) -> bool:
    """Whether any entry names one side."""
    return any(split_side(entry)[1] is not None for entry in entries or ())


def is_shown(side: str | None) -> bool:
    """Whether *side* is a half of a picture, not a hemisphere of the animal."""
    return side is not None and side not in HEMISPHERES


@dataclass(frozen=True)
class PlaneSides:
    """Which pixels of one native atlas plane lie on each side.

    ``left`` marks the animal's left hemisphere. ``shown_first`` marks the
    first half of the picture's pair ``shown_names``
    (:data:`SHOWN_LEFT_RIGHT` or :data:`SHOWN_TOP_BOTTOM`: its left or its
    top); both are None when no placement was given to tell them by.
    """

    left: np.ndarray
    shown_first: np.ndarray | None = None
    shown_names: tuple[str, str] | None = None


def plane_sides(
    planes: AtlasPlanes, native_to_display: np.ndarray | None = None, *, shown: bool = False
) -> PlaneSides:
    """The sides of one plane.

    *native_to_display* is the placement's linear part (2x2, or the 3x3/2x3
    matrix; only its first two columns of the first two rows are read)
    mapping native plane pixels to the displayed section frame; *shown* asks
    for the picture's halves too, which need it. ``PRECONDITION`` for a
    sagittal plane, a plane too small to have sides, and, for the picture's
    halves, a degenerate placement, a plane that does not cross the midline
    and a midline at 45 degrees.
    """
    if planes.plane == UNSIDED_PLANE:
        raise Refused(
            RefusalCode.PRECONDITION,
            "A sagittal section lies within one hemisphere, so a "
            "region cannot be limited to one side.",
        )
    if min(planes.grid_shape) < 2:
        raise Refused(RefusalCode.PRECONDITION, "The atlas plane is too small to have sides.")
    left = planes.left_hemisphere()
    if not shown:
        return PlaneSides(left=left)
    if native_to_display is None:
        raise ValueError("A side of the picture needs the section's placement")
    axis = atlas_space_context(planes.atlas).ml_axis_index
    gradient = np.asarray(planes.pixel_to_index()[axis, :2], dtype=np.float64)
    high = left if planes.left_is_high_index else ~left
    linear = np.asarray(native_to_display, dtype=np.float64)[:2, :2]
    if not np.isfinite(linear).all() or abs(np.linalg.det(linear)) < 1e-12:
        raise Refused(RefusalCode.PRECONDITION, "The placement is degenerate, so it has no sides.")
    drawn = np.linalg.inv(linear).T @ gradient
    if not np.isfinite(drawn).all() or np.hypot(*drawn) < 1e-9:
        raise Refused(RefusalCode.PRECONDITION, "The atlas plane does not cross the midline.")
    if abs(abs(drawn[0]) - abs(drawn[1])) <= DIAGONAL_TOLERANCE * max(abs(drawn[0]), abs(drawn[1])):
        raise Refused(
            RefusalCode.PRECONDITION,
            "This placement turns the midline to 45 degrees, so the picture has "
            f"neither a left and right nor a top and bottom half: name a hemisphere "
            f"({HEMISPHERES[0]} or {HEMISPHERES[1]}).",
        )
    if abs(drawn[0]) > abs(drawn[1]):
        return PlaneSides(left, ~high if drawn[0] > 0 else high, SHOWN_LEFT_RIGHT)
    return PlaneSides(left, ~high if drawn[1] > 0 else high, SHOWN_TOP_BOTTOM)


def sides_for(
    entries: Iterable[str | int],
    planes: AtlasPlanes,
    native_to_display: np.ndarray | None = None,
) -> PlaneSides | None:
    """The sides of one plane that *entries* need: None when no entry names a
    side, the picture's halves only when one names them
    (:func:`plane_sides`)."""
    named = [split_side(entry)[1] for entry in entries]
    if not any(named):
        return None
    return plane_sides(planes, native_to_display, shown=any(is_shown(side) for side in named))


def restrict(mask: np.ndarray, side: str | None, sides: PlaneSides | None) -> np.ndarray:
    """*mask* limited to one side (unchanged for no side).

    *sides* is the plane's (:func:`sides_for`); a half the picture does not
    have is refused (``PRECONDITION``) with the pair it has.
    """
    if side is None:
        return mask
    if sides is None:
        raise ValueError("A one-sided region needs the plane's sides")
    if side in HEMISPHERES:
        return np.asarray(mask & (sides.left if side == LEFT else ~sides.left), dtype=bool)
    names, first = sides.shown_names, sides.shown_first
    if names is None or first is None:
        raise ValueError("A side of the picture needs the section's placement")
    if side not in names:
        runs = "vertically" if names == SHOWN_LEFT_RIGHT else "horizontally"
        raise Refused(
            RefusalCode.PRECONDITION,
            f"On this picture the midline runs {runs}, so its "
            f"halves are {names[0]!r} and {names[1]!r}, not {side!r}: name "
            f'one of those (e.g. "<acronym>:{names[0]}"), or a hemisphere '
            f"({HEMISPHERES[0]} or {HEMISPHERES[1]}).",
        )
    return np.asarray(mask & (first if side == names[0] else ~first), dtype=bool)


def _effective_sides(
    sides: PlaneSides | None, left_hemisphere: np.ndarray | None
) -> PlaneSides | None:
    if sides is not None:
        return sides
    if left_hemisphere is not None:
        return PlaneSides(left=np.asarray(left_hemisphere, dtype=bool))
    return None


@dataclass(frozen=True, eq=False)
class Region:
    """One resolved entry: ``entry`` as it was given, the ``name`` and
    ``side`` it splits into, the id it names (``root``) and its ``ids``
    (sorted 1-D ``int64`` numpy array, descendants included)."""

    entry: str
    name: str
    side: str | None
    root: int
    ids: np.ndarray

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Region):
            return NotImplemented
        return (
            self.entry == other.entry
            and self.name == other.name
            and self.side == other.side
            and self.root == other.root
            and np.array_equal(self.ids, other.ids)
        )


@dataclass(frozen=True, eq=False)
class Regions:
    """Region entries resolved against an atlas (:meth:`of`).

    Attributes
    ----------
    atlas
        The BrainGlobe atlas.
    entries
        One :class:`Region` per entry, in the order given.
    """

    atlas: Any
    entries: tuple[Region, ...]

    @classmethod
    def of(cls, atlas: Any, entries: str | int | Iterable[str | int]) -> Regions:
        """*entries* (acronyms or ids, each optionally with a side) resolved
        against *atlas*. ``ValueError`` for an unknown side, and
        :class:`Refused` ``NOT_FOUND`` for unknown structures, listing the
        closest structures in this atlas."""
        table = structure_table(atlas)
        by_acronym = {str(r.get("acronym", "")).lower(): sid for sid, r in table.items()}
        items: Iterable[str | int] = (entries,) if isinstance(entries, (str, int)) else entries
        parsed = [(str(entry).strip(), *split_side(entry)) for entry in items]
        roots: list[int | None] = []
        for _entry, name, _side in parsed:
            if name.isdigit():
                roots.append(int(name) if int(name) in table else None)
            else:
                roots.append(by_acronym.get(name.lower()))
        unknown = list(
            dict.fromkeys(
                name
                for (_entry, name, _side), root in zip(parsed, roots, strict=True)
                if root is None
            )
        )
        if unknown:
            suggestions: dict[str, list[str]] = {}
            hints: list[str] = []
            for name in unknown:
                matches = suggest_structures(table.values(), name, limit=5)
                formatted = [f"{row['acronym']} ({row['name']})" for row in matches]
                if formatted:
                    suggestions[name] = formatted
                    hints.append(f"{name}: {', '.join(formatted)}")
            message = "Unknown atlas structures: " + ", ".join(unknown)
            if hints:
                message += ". Closest structures: " + "; ".join(hints)
            raise Refused(
                RefusalCode.NOT_FOUND,
                message,
                unknown=unknown,
                suggestions=suggestions,
            )
        return cls(
            atlas,
            tuple(
                Region(
                    entry,
                    name,
                    side,
                    root,
                    np.array(sorted(with_descendants(atlas, [root])), dtype=np.int64),
                )
                for (entry, name, side), root in zip(parsed, roots, strict=True)
                if root is not None
            ),
        )

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[Region]:
        return iter(self.entries)

    def __getitem__(self, key: int | str) -> Region:
        if isinstance(key, int):
            return self.entries[key]
        needle = key.strip()
        for region in self.entries:
            if region.entry == needle or region.name == needle:
                return region
        lower = needle.lower()
        for region in self.entries:
            if region.entry.lower() == lower or region.name.lower() == lower:
                return region
        raise KeyError(key)

    def __repr__(self) -> str:
        listed = ", ".join(f"{region.entry} ({len(region.ids)} ids)" for region in self.entries)
        return f"Regions({getattr(self.atlas, 'atlas_name', 'atlas')}: {listed})"

    @property
    def ids(self) -> np.ndarray:
        """Sorted 1-D ``int64`` union of every entry's ids (descendants included)."""
        if not self.entries:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate([region.ids for region in self.entries])).astype(np.int64)

    @property
    def names(self) -> tuple[str, ...]:
        """The entries as given."""
        return tuple(region.entry for region in self.entries)

    @property
    def sides(self) -> tuple[str | None, ...]:
        """Each entry's side, None for both hemispheres."""
        return tuple(region.side for region in self.entries)

    @property
    def whole_ids(self) -> frozenset[int]:
        """The ids (with descendants) of the entries that name no side."""
        return frozenset(
            int(value)
            for region in self.entries
            if region.side is None
            for value in region.ids.tolist()
        )

    @property
    def roots(self) -> frozenset[int]:
        """The id each entry names, its descendants left out."""
        return frozenset(region.root for region in self.entries)

    def merged(self, name: str = "") -> Regions:
        """The entries as one region, the union of their ids; ``ValueError``
        unless they share one side. *name* is what it is called (default: the
        entries joined by ``+``)."""
        sides = set(self.sides)
        if len(sides) != 1:
            raise ValueError("regions merge when there is one at least and all name the same side")
        side = next(iter(sides), None)
        ids = self.ids
        called = name or "+".join(region.name for region in self.entries)
        entry = called if side is None else f"{called}{SEPARATOR}{side}"
        return Regions(self.atlas, (Region(entry, called, side, self.entries[0].root, ids),))

    def membership(self, ids: np.ndarray) -> np.ndarray:
        """``(len(ids), R)`` bool: which of *ids* each entry holds, its side
        left aside."""
        if not self.entries:
            return np.zeros((len(ids), 0), dtype=bool)
        return np.stack([np.isin(ids, region.ids) for region in self.entries], axis=1)

    def masks(
        self,
        labels: np.ndarray,
        sides: PlaneSides | None = None,
        *,
        left_hemisphere: np.ndarray | None = None,
    ) -> np.ndarray:
        """``(R, *labels.shape)`` bool: the pixels of the label map *labels*
        each entry covers. *sides* (:func:`sides_for`) or *left_hemisphere*
        is needed only when an entry names a side."""
        if not self.entries:
            return np.zeros((0, *np.shape(labels)), dtype=bool)
        resolved = _effective_sides(sides, left_hemisphere)
        return np.stack(
            [
                restrict(np.isin(labels, region.ids), region.side, resolved)
                for region in self.entries
            ]
        ).reshape(len(self.entries), *np.shape(labels))

    def mask(
        self,
        labels: np.ndarray,
        sides: PlaneSides | None = None,
        *,
        left_hemisphere: np.ndarray | None = None,
    ) -> np.ndarray:
        """The pixels of *labels* any entry covers (:meth:`masks`)."""
        resolved = _effective_sides(sides, left_hemisphere)
        covered = np.zeros(np.shape(labels), dtype=bool)
        for region in self.entries:
            covered |= restrict(np.isin(labels, region.ids), region.side, resolved)
        return covered

    def sides_on(
        self, planes: AtlasPlanes, native_to_display: np.ndarray | None = None
    ) -> PlaneSides | None:
        """The sides of one plane these entries need (:func:`sides_for`)."""
        return sides_for(self.names, planes, native_to_display)


def ventricle_ids(atlas: Any) -> frozenset[int]:
    """The ventricular system (``VS`` and descendants); empty when the atlas has no ``VS``."""
    roots = {
        sid
        for sid, r in structure_table(atlas).items()
        if str(r.get("acronym", "")) in VENTRICLE_ACRONYMS
    }
    return with_descendants(atlas, roots)


def structure_acronyms(atlas: Any, ids: Iterable[int]) -> dict[int, str]:
    """Acronym per id (the id itself when the atlas has no record)."""
    table = {sid: str(r.get("acronym", r["id"])) for sid, r in structure_table(atlas).items()}
    return {int(i): table.get(int(i), str(int(i))) for i in ids}
