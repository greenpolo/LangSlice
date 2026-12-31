"""Linear registrations made elsewhere, read as plain data.

A user who already registered a stack linearly brings that registration and runs only the
nonlinear step on top. This module reads the file; :mod:`langslice.job.imports.placements` turns
its entries into LangSlice placements, through the exact inverse of the geometry the job draws
with (:func:`langslice.core.maps.imported.placement_from_pixel_map`). Nothing is written to the
job.

A QuickNII anchoring places the image by fractions of its width and height, so it applies to
the job's file at any resolution; an image of another aspect ratio is placed by the same
fractions and said (``problems``). QuickNII coordinates are voxel edges on the target's grid
(the Allen CCFv3 target is the 25 um volume whatever the job's resolution), and a registration
whose target is not the job atlas's is refused. VisuAlign markers
(``[x, y, nx, ny]``: the anchored atlas point ``(x, y)`` moved to the section point
``(nx, ny)``) are returned raw and rescaled to the job file's pixel coordinates, never turned
into a deformation record, which needs VisuAlign's own interpolation between markers.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast


@dataclass(frozen=True)
class RegistrationEntry:
    """One section of a registration file as written there.

    ``anchoring`` is the nine numbers in the target's voxel space, for an image of ``size``
    (width, height; None when not given). ``markers`` are VisuAlign's.
    """

    filename: str
    nr: int | None = None
    size: tuple[int, int] | None = None
    anchoring: tuple[float, ...] | None = None
    markers: list[list[float]] = field(default_factory=list)
    problem: str | None = None


@dataclass(frozen=True)
class RegistrationFile:
    """A registration file as read (:func:`read_registration`)."""

    path: str
    format: str
    target: str | None
    aligner: str | None
    entries: list[RegistrationEntry]


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _size(width: Any, height: Any) -> tuple[int, int] | None:
    w, h = _number(width), _number(height)
    if w is None or h is None or w <= 0 or h <= 0:
        return None
    return int(round(w)), int(round(h))


def _nr(value: Any) -> int | None:
    number = _number(value)
    return None if number is None else int(round(number))


def _anchoring(values: Sequence[Any] | None) -> tuple[tuple[float, ...] | None, str | None]:
    if values is None:
        return None, "no anchoring"
    numbers = [_number(value) for value in values]
    if len(numbers) != 9 or any(number is None for number in numbers):
        return None, "the anchoring is not nine finite numbers"
    return tuple(cast(float, number) for number in numbers), None


def _markers(raw: Any) -> list[list[float]]:
    if not isinstance(raw, list) or not raw:
        return []
    rows = [raw] if all(not isinstance(value, list) for value in raw) else raw
    markers = []
    for row in rows:
        if isinstance(row, list) and len(row) >= 4:
            values = [_number(value) for value in row[:4]]
            if all(value is not None for value in values):
                markers.append([cast(float, value) for value in values])
    return markers


def _quint_json(path: str, data: dict[str, Any]) -> RegistrationFile:
    entries = []
    for row in data.get("slices") or []:
        if not isinstance(row, dict):
            continue
        anchoring, problem = _anchoring(row.get("anchoring"))
        entries.append(
            RegistrationEntry(
                filename=str(row.get("filename", "")),
                nr=_nr(row.get("nr")),
                size=_size(row.get("width"), row.get("height")),
                anchoring=anchoring,
                markers=_markers(row.get("markers")),
                problem=problem,
            )
        )
    kind = "visualign-json" if any(entry.markers for entry in entries) else "quicknii-json"
    return RegistrationFile(
        path=path,
        format=kind,
        target=_text(data.get("target")),
        aligner=_text(data.get("aligner")),
        entries=entries,
    )


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def read_registration(path: str | os.PathLike[str]) -> RegistrationFile:
    """Read a QUINT JSON registration file: ``quicknii-json`` / ``visualign-json`` (what
    QuickNII, VisuAlign and DeepSlice write; VisuAlign when any slice has markers).
    ``ValueError`` for a file that is not one.
    """
    text_path = str(path)
    raw = Path(text_path).read_text(encoding="utf-8-sig")
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{text_path}: not JSON") from exc
    if isinstance(data, dict) and isinstance(data.get("slices"), list):
        return _quint_json(text_path, data)
    raise ValueError(f"{text_path}: not a QUINT (QuickNII/VisuAlign/DeepSlice) JSON")
