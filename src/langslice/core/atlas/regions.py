"""Atlas regions by name: which ids they hold, and which side of them."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np

from langslice.core.atlas.ontology import ontology_of
from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.refusal import RefusedError
from langslice.core.space import atlas_space_context

Hemisphere = Literal["left", "right"]
PictureHalf = Literal["shown_left", "shown_right", "shown_top", "shown_bottom"]
Side = Hemisphere | PictureHalf

LEFT: Hemisphere = "left"
HEMISPHERES: tuple[Hemisphere, Hemisphere] = ("left", "right")
SHOWN_LEFT_RIGHT: tuple[PictureHalf, PictureHalf] = ("shown_left", "shown_right")
SHOWN_TOP_BOTTOM: tuple[PictureHalf, PictureHalf] = ("shown_top", "shown_bottom")
SIDES: tuple[Side, ...] = (*HEMISPHERES, *SHOWN_LEFT_RIGHT, *SHOWN_TOP_BOTTOM)
UNSIDED_PLANE = "sagittal"
DIAGONAL_TOLERANCE = 1e-6
SEPARATOR = ":"
VENTRICLE_ACRONYMS = ("VS",)


def split_side(entry: str | int) -> tuple[str, Side | None]:
    """``(region, side or None)`` of one entry; ``ValueError`` for an unknown side."""
    text = str(entry).strip()
    if SEPARATOR not in text:
        return text, None
    region, _, side = text.rpartition(SEPARATOR)
    side = side.strip().lower()
    if side not in SIDES:
        raise ValueError(f"Unknown side {side!r} in {text!r}: use {' or '.join(SIDES)}")
    return region.strip(), cast(Side, side)


def has_sides(entries: Iterable[str | int] | None) -> bool:
    """Whether any entry names one side."""
    return any(split_side(entry)[1] is not None for entry in entries or ())


def is_shown(side: Side | None) -> bool:
    """Whether *side* is a half of a picture, not a hemisphere of the animal."""
    return side is not None and side not in HEMISPHERES


@dataclass(frozen=True)
class Halves:
    """A picture's two halves: *names* (:data:`SHOWN_LEFT_RIGHT` or
    :data:`SHOWN_TOP_BOTTOM`) and *first*, the pixels in the first of them."""

    names: tuple[PictureHalf, PictureHalf]
    first: np.ndarray


@dataclass(frozen=True)
class PlaneSides:
    """Which pixels of one native atlas plane lie on each side: ``left`` the animal's
    left hemisphere, ``halves`` the picture's halves (None when no placement was given)."""

    left: np.ndarray
    halves: Halves | None = None


def plane_sides(
    planes: AtlasPlanes, native_to_display: np.ndarray | None = None, *, shown: bool = False
) -> PlaneSides:
    """The sides of one plane.

    *native_to_display* is the placement's linear part (2x2, or the 3x3/2x3
    matrix; only the first two columns of the first two rows are read) mapping
    native plane pixels to the displayed section frame; *shown* asks for the
    picture's halves too, which need it. Refused for a sagittal plane,
    a plane too small to have sides, and, for the picture's halves, a
    degenerate placement, a plane that does not cross the midline and a midline
    at 45 degrees.
    """
    if planes.plane == UNSIDED_PLANE:
        raise RefusedError(
            "A sagittal section lies within one hemisphere, so a "
            "region cannot be limited to one side.",
        )
    if min(planes.grid_shape) < 2:
        raise RefusedError("The atlas plane is too small to have sides.")
    left = planes.left_hemisphere()
    if not shown:
        return PlaneSides(left)
    if native_to_display is None:
        raise ValueError("A side of the picture needs the section's placement")
    axis = atlas_space_context(planes.atlas).ml_axis_index
    gradient = np.asarray(planes.pixel_to_index()[axis, :2], dtype=np.float64)
    high = left if planes.left_is_high_index else ~left
    linear = np.asarray(native_to_display, dtype=np.float64)[:2, :2]
    if not np.isfinite(linear).all() or abs(np.linalg.det(linear)) < 1e-12:
        raise RefusedError("The placement is degenerate, so it has no sides.")
    drawn = np.linalg.inv(linear).T @ gradient
    if not np.isfinite(drawn).all() or np.hypot(*drawn) < 1e-9:
        raise RefusedError("The atlas plane does not cross the midline.")
    if abs(abs(drawn[0]) - abs(drawn[1])) <= DIAGONAL_TOLERANCE * max(abs(drawn[0]), abs(drawn[1])):
        raise RefusedError(
            "This placement turns the midline to 45 degrees, so the picture has "
            f"neither a left and right nor a top and bottom half: name a hemisphere "
            f"({HEMISPHERES[0]} or {HEMISPHERES[1]}).",
        )
    across = abs(drawn[0]) > abs(drawn[1])
    first = ~high if drawn[0 if across else 1] > 0 else high
    return PlaneSides(left, Halves(SHOWN_LEFT_RIGHT if across else SHOWN_TOP_BOTTOM, first))


def sides_for(
    entries: Iterable[str | int],
    planes: AtlasPlanes,
    native_to_display: np.ndarray | None = None,
) -> PlaneSides | None:
    """The sides of one plane that *entries* need: None when no entry names a
    side, the picture's halves only when one names them.
    """
    named: list[Side | None] = [split_side(entry)[1] for entry in entries]
    if not any(named):
        return None
    return plane_sides(planes, native_to_display, shown=any(is_shown(side) for side in named))


def restrict(mask: np.ndarray, side: Side | None, sides: PlaneSides | None) -> np.ndarray:
    """*mask* limited to one side (unchanged for no side).

    *sides* is the plane's (:func:`sides_for`); a half the picture does not
    have is refused with the pair it has.
    """
    if side is None:
        return mask
    if sides is None:
        raise ValueError("A one-sided region needs the plane's sides")
    if side in HEMISPHERES:
        return np.asarray(mask & (sides.left if side == LEFT else ~sides.left), dtype=bool)
    if sides.halves is None:
        raise ValueError("A side of the picture needs the section's placement")
    names = sides.halves.names
    if side not in names:
        runs = "vertically" if names == SHOWN_LEFT_RIGHT else "horizontally"
        raise RefusedError(
            f"On this picture the midline runs {runs}, so its "
            f"halves are {names[0]!r} and {names[1]!r}, not {side!r}: name "
            f'one of those (e.g. "<acronym>:{names[0]}"), or a hemisphere '
            f"({HEMISPHERES[0]} or {HEMISPHERES[1]}).",
        )
    first = sides.halves.first
    return np.asarray(mask & (first if side == names[0] else ~first), dtype=bool)


@dataclass(frozen=True, eq=False)
class Region:
    """One resolved entry: ``entry`` as given, the ``name`` and ``side`` it splits
    into, the id it names (``root``) and its ``ids`` (sorted 1-D ``int64``
    array, descendants included).
    """

    entry: str
    name: str
    side: Side | None
    root: int
    ids: np.ndarray

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Region):
            return NotImplemented
        same = (self.entry, self.name, self.side, self.root)
        return same == (other.entry, other.name, other.side, other.root) and np.array_equal(
            self.ids, other.ids
        )


@dataclass(frozen=True, eq=False)
class RegionSet:
    """Region entries resolved against an atlas (:meth:`of`).

    Attributes
    ----------
    entries
        One :class:`Region` per entry, in the order given.
    """

    atlas: Any
    entries: tuple[Region, ...]

    @classmethod
    def of(cls, atlas: Any, entries: str | int | Iterable[str | int]) -> RegionSet:
        """*entries* (acronyms, full names or ids, any case, each optionally with
        a side) resolved against *atlas*. :class:`RefusedError` for an unknown side,
        and for unknown structures, listing the closest in this atlas.
        """
        tree = ontology_of(atlas)
        by_acronym = {text.lower(): sid for sid, text in tree.acronym.items()}
        by_name = {text.lower(): sid for sid, text in tree.name.items()}
        items: Iterable[str | int] = (entries,) if isinstance(entries, (str, int)) else entries
        try:
            parsed = [(str(entry).strip(), *split_side(entry)) for entry in items]
        except ValueError as exc:
            raise RefusedError(str(exc)) from exc
        roots: list[int | None] = []
        for _entry, name, _side in parsed:
            if name.isdigit():
                roots.append(int(name) if int(name) in tree else None)
            else:
                roots.append(by_acronym.get(name.lower(), by_name.get(name.lower())))
        named = list(zip(parsed, roots, strict=True))
        unknown = list(dict.fromkeys(name for (_, name, _), root in named if root is None))
        if unknown:
            suggestions: dict[str, list[str]] = {}
            for name in unknown:
                close = [f"{tree.acronym[sid]} ({tree.name[sid]})" for sid in tree.suggest(name)]
                if close:
                    suggestions[name] = close
            hints = "; ".join(f"{name}: {', '.join(close)}" for name, close in suggestions.items())
            message = "Unknown atlas structures: " + ", ".join(unknown)
            if hints:
                message += ". Closest structures: " + hints
            raise RefusedError(message, unknown=unknown, suggestions=suggestions)
        return cls(
            atlas,
            tuple(
                Region(entry, name, side, root, tree.with_descendants([root]))
                for (entry, name, side), root in named
                if root is not None
            ),
        )

    @classmethod
    def of_ids(cls, atlas: Any, ids: Iterable[int]) -> RegionSet:
        """The regions *ids* of *atlas*, each once, each entry its acronym."""
        tree = ontology_of(atlas)
        made = (
            Region(tree.acronym[sid], tree.acronym[sid], None, sid, tree.with_descendants([sid]))
            for sid in dict.fromkeys(int(sid) for sid in ids)
        )
        return cls(atlas, tuple(made))

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self) -> Iterator[Region]:
        return iter(self.entries)

    def __getitem__(self, index: int) -> Region:
        return self.entries[index]

    def __repr__(self) -> str:
        listed = ", ".join(f"{region.entry} ({len(region.ids)} ids)" for region in self.entries)
        return f"RegionSet({getattr(self.atlas, 'atlas_name', 'atlas')}: {listed})"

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
    def sides(self) -> tuple[Side | None, ...]:
        """Each entry's side, None for both hemispheres."""
        return tuple(region.side for region in self.entries)

    @property
    def acronyms(self) -> tuple[str, ...]:
        """Each entry's acronym in the atlas, its side left aside."""
        return tuple(ontology_of(self.atlas).acronym[region.root] for region in self.entries)

    def masks(self, labels: np.ndarray, sides: PlaneSides | None = None) -> np.ndarray:
        """``(R, *labels.shape)`` bool: the pixels of the label map *labels*
        each entry covers. *sides* (:meth:`sides_on`) is needed only when an entry
        names a side."""
        if not self.entries:
            return np.zeros((0, *np.shape(labels)), dtype=bool)
        return np.stack(
            [restrict(np.isin(labels, region.ids), region.side, sides) for region in self.entries]
        )

    def mask(self, labels: np.ndarray, sides: PlaneSides | None = None) -> np.ndarray:
        """The pixels of *labels* any entry covers (:meth:`masks`)."""
        covered = np.zeros(np.shape(labels), dtype=bool)
        for region in self.entries:
            covered |= restrict(np.isin(labels, region.ids), region.side, sides)
        return covered

    def sides_on(
        self, planes: AtlasPlanes, native_to_display: np.ndarray | None = None
    ) -> PlaneSides | None:
        """The sides of one plane these entries need (:func:`sides_for`)."""
        return sides_for(self.names, planes, native_to_display)

    def member_of(self, labels: np.ndarray) -> np.ndarray:
        """*labels* (label ids, any shape) as the number of the member that holds
        each (1 for the first entry, 0 where none does), the most specific one
        (fewest ids) when several do. Sides are not applied: mask a side
        afterwards.
        """
        held = np.asarray(labels)
        found, back = np.unique(held, return_inverse=True)
        out = np.zeros(found.shape, dtype=np.int64)
        taken = np.zeros(found.shape, dtype=bool)
        for k in sorted(range(len(self.entries)), key=lambda k: len(self.entries[k].ids)):
            inside = np.isin(found, self.entries[k].ids) & ~taken
            out[inside] = k + 1
            taken |= inside
        return out[back].reshape(held.shape)


def ventricle_ids(atlas: Any) -> frozenset[int]:
    """The ventricular system (``VS`` and descendants); empty when the atlas has no ``VS``."""
    tree = ontology_of(atlas)
    roots = [sid for sid, acronym in tree.acronym.items() if acronym in VENTRICLE_ACRONYMS]
    return frozenset(int(sid) for sid in tree.with_descendants(roots))


def structure_acronyms(atlas: Any, ids: Iterable[int]) -> dict[int, str]:
    """Acronym per id (the id itself when the atlas has no record)."""
    named = ontology_of(atlas).acronym
    return {int(i): named.get(int(i), str(int(i))) for i in ids}
