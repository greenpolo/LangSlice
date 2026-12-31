"""Linear registrations made elsewhere (QuickNII, VisuAlign, DeepSlice JSON), read as plain
data and matched to the job's sections; :mod:`langslice.job.imports.placements` turns them
into placements. A QuickNII anchoring places the image by fractions of its width and height on
the target's voxel grid; VisuAlign markers are counted, never imported."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import JsonValue, TypeAdapter, ValidationError

from langslice.job.exports.quint import base_name, section_number

COPY_NUMBER = re.compile(r"_s\d+$")
JSON_OBJECT: TypeAdapter[dict[str, JsonValue]] = TypeAdapter(dict[str, JsonValue])


class AmbiguousMatchError(ValueError):
    """The file's entries cannot be matched to the job's sections one to one."""


@dataclass(frozen=True)
class RegistrationEntry:
    """One section of a registration file: the nine anchoring numbers on the target's voxel
    grid for an image of ``size`` (width, height; None when not given), or why there are none,
    and whether VisuAlign markers were written for it."""

    filename: str
    nr: int | None = None
    size: tuple[int, int] | None = None
    anchoring: tuple[float, ...] | None = None
    markers: bool = False
    problem: str | None = None


@dataclass(frozen=True)
class RegistrationFile:
    """A registration file as read (:func:`read_registration`)."""

    path: str
    format: str
    target: str | None
    aligner: str | None
    entries: list[RegistrationEntry]


def _number(value: JsonValue) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _entry(row: dict[str, JsonValue]) -> RegistrationEntry:
    given = row.get("anchoring")
    numbers = [_number(value) for value in given] if isinstance(given, list) else []
    anchoring = tuple(number for number in numbers if number is not None)
    good = len(anchoring) == len(numbers) == 9
    problem = (
        "no anchoring"
        if given is None
        else None
        if good
        else "the anchoring is not nine finite numbers"
    )
    width, height, nr = (_number(row.get(key)) for key in ("width", "height", "nr"))
    sized = width is not None and height is not None and width > 0 and height > 0
    return RegistrationEntry(
        filename=str(row.get("filename", "")),
        nr=None if nr is None else round(nr),
        size=(round(width), round(height)) if sized and width and height else None,
        anchoring=anchoring if good else None,
        markers=bool(row.get("markers")),
        problem=problem,
    )


def read_registration(path: str | os.PathLike[str]) -> RegistrationFile:
    """Read a QUINT JSON registration file (``visualign-json`` when any slice has markers, else
    ``quicknii-json``); ``ValueError`` for a file that is not one."""
    text = str(path)
    try:
        held = JSON_OBJECT.validate_json(Path(text).read_bytes().removeprefix(b"\xef\xbb\xbf"))
    except ValidationError as exc:
        raise ValueError(f"{text}: not a QUINT (QuickNII/VisuAlign/DeepSlice) JSON") from exc
    rows = held.get("slices")
    if not isinstance(rows, list):
        raise ValueError(f"{text}: not a QUINT (QuickNII/VisuAlign/DeepSlice) JSON")
    entries = [_entry(row) for row in rows if isinstance(row, dict)]
    target, aligner = held.get("target"), held.get("aligner")
    return RegistrationFile(
        path=text,
        format="visualign-json" if any(e.markers for e in entries) else "quicknii-json",
        target=None if target is None else str(target),
        aligner=None if aligner is None else str(aligner),
        entries=entries,
    )


def _stem(name: str) -> str:
    return Path(base_name(name)).stem.casefold()


def _same_number(name: str, section: str) -> bool:
    number = section_number(name)
    return number is not None and number == section_number(section)


RULES: tuple[tuple[str, Callable[[str, str], bool]], ...] = (
    ("exact", lambda name, section: base_name(name) == section),
    ("stem", lambda name, section: _stem(name) == _stem(section)),
    ("export copy", lambda name, section: COPY_NUMBER.sub("", _stem(name)) == _stem(section)),
    ("section number", _same_number),
)
"""How an entry's last path component matches a section, tried in order: the same name; the
same stem ignoring case; the stem of an export copy (``_sNNN`` dropped); the one ``_sNNN``
number."""


def match_sections(names: Sequence[str], section_ids: Iterable[str]) -> dict[int, tuple[str, str]]:
    """Entry index -> ``(section id, rule)``; the first rule that finds anything wins.
    :class:`AmbiguousMatchError` when an entry matches two sections, or two entries one
    section."""
    ids = list(section_ids)
    matched: dict[int, tuple[str, str]] = {}
    for index, name in enumerate(names):
        for rule, test in RULES:
            hits = [section for section in ids if test(name, section)]
            if len(hits) > 1:
                raise AmbiguousMatchError(f"{name!r} matches several sections by {rule}: {hits}")
            if hits:
                matched[index] = (hits[0], rule)
                break
    taken: dict[str, list[str]] = {}
    for index, (section, _rule) in matched.items():
        taken.setdefault(section, []).append(names[index])
    if doubles := {section: found for section, found in taken.items() if len(found) > 1}:
        raise AmbiguousMatchError(
            "several entries match one section: "
            + "; ".join(f"{section}: {found}" for section, found in sorted(doubles.items()))
        )
    return matched
