"""The status table: one row per section, as data for the doors.

Not a picture: the rows every write answers with, ``status`` returns whole, and
the opening and the job statement print as text (:func:`status_text`). Every
row has every key; a door that wants fewer drops the empty ones.
"""

from __future__ import annotations

from typing import Literal, TypedDict

from langslice.core.jsonable import JsonValue
from langslice.core.stack.affine import StoredAffine
from langslice.core.stack.deformation import DeformationRef
from langslice.core.stack.images import LayerKind
from langslice.core.stack.section import INITIAL, PositionSource, SectionRecord
from langslice.core.stack.stack import Stack

PER_SECTION: Literal["per section"] = "per section"


class Angles(TypedDict):
    """Cutting angles in degrees."""

    pitch: float
    yaw: float


class AffineRow(TypedDict, total=False):
    """A transform as a row says it: what made it, its affine parameters and ``mirrored``."""

    kind: str | None
    rotation_deg: float
    scale_x: float
    scale_y: float
    shear: float
    translate_x_mm: float
    translate_y_mm: float
    pivot: list[float]
    mirrored: bool


class DeformationRow(TypedDict):
    """A deformation as a row says it: the last step's method and settings, every step's
    method first first."""

    method: str
    steps: list[str]
    settings: dict[str, JsonValue]


class LandmarkCounts(TypedDict):
    """A section's landmark pairs: all of them, and those placed against another atlas plane."""

    total: int
    stale: int


class LayerRow(TypedDict):
    """A layer a script left on the section."""

    name: str
    kind: LayerKind
    frame: str
    tool: str


class StatusRow(TypedDict):
    """One section of the status table (see :func:`status_rows`)."""

    id: str
    position_mm: float
    position_source: PositionSource
    delta_to_next_mm: float | None
    flip: bool
    rotation_deg: float
    cutting_angles_deg: Angles | None
    damaged: bool
    damaged_regions: list[str]
    damage_note: str
    damage_by_user: bool
    transform: AffineRow | None
    deformation: DeformationRow | None
    landmarks: LandmarkCounts | None
    layers: list[LayerRow]


def stack_angles_entry(state: Stack) -> Angles | Literal["per section"]:
    """A status reply's ``cutting_angles_deg``: the stack's angles, or :data:`PER_SECTION`."""
    if state.mixed_angles:
        return PER_SECTION
    pitch, yaw = state.stack_angles
    return {"pitch": pitch, "yaw": yaw}


def _transform(transform: StoredAffine | None) -> AffineRow | None:
    if transform is None:
        return None
    row = AffineRow(kind=transform.kind, mirrored=transform.mirrored)
    if transform.physical is not None:
        physical = transform.physical
        for name in ("rotation_deg", "scale_x", "scale_y", "shear"):
            value = getattr(physical, name)
            if value is not None:
                row[name] = float(value)
        if physical.translate_x_mm is not None:
            row["translate_x_mm"] = float(physical.translate_x_mm)
        if physical.translate_y_mm is not None:
            row["translate_y_mm"] = float(physical.translate_y_mm)
        if physical.pivot is not None:
            row["pivot"] = [float(v) for v in physical.pivot]
    return row


def _deformation(deformation: DeformationRef | None) -> DeformationRow | None:
    if deformation is None:
        return None
    if not deformation.steps:
        return {"method": "unknown", "steps": [], "settings": {}}
    last = deformation.steps[-1]
    return {
        "method": last.method,
        "steps": [step.method for step in deformation.steps],
        "settings": dict(last.settings),
    }


def status_rows(state: Stack, host_damaged: frozenset[str] = frozenset()) -> list[StatusRow]:
    """One row per section in corrected order, as data only: no verdict.

    ``position_source`` says who set ``position_mm``: ``initial`` (the job's
    start and spacing), ``input`` (the host) or ``written`` (a tool or a
    script). ``delta_to_next_mm`` is the signed distance to the next section in
    corrected order, null for the last. ``damaged_regions`` are the marked
    regions (``damaged``: it has some); a ``damage_note`` may stand alone, and
    ``damage_by_user`` says the user gave the section one (*host_damaged*).
    ``cutting_angles_deg`` is the section's own when the sections' angles
    differ, else null. ``landmarks`` counts the section's pairs (null without
    any); ``layers`` lists the layers scripts left on it.
    """
    from langslice.core.geometry.landmarks import landmark_counts

    ordered = state.in_order()
    mixed = state.mixed_angles
    rows: list[StatusRow] = []
    for index, section in enumerate(ordered):
        after = ordered[index + 1] if index + 1 < len(ordered) else None
        rows.append(
            {
                "id": section.id,
                "position_mm": round(section.position_mm, 3),
                "position_source": section.position_source,
                "delta_to_next_mm": (
                    None if after is None else round(after.position_mm - section.position_mm, 3)
                ),
                "flip": section.flip,
                "rotation_deg": section.rotation_deg,
                "cutting_angles_deg": _angles(section) if mixed else None,
                "damaged": section.damaged,
                "damaged_regions": list(section.damaged_regions),
                "damage_note": section.damage_note,
                "damage_by_user": section.id in host_damaged,
                "transform": _transform(section.transform),
                "deformation": _deformation(section.deformation),
                "landmarks": landmark_counts(state, section),
                "layers": [
                    {"name": ref.name, "kind": ref.kind, "frame": ref.frame, "tool": ref.tool}
                    for ref in section.layers
                ],
            }
        )
    return rows


def _angles(section: SectionRecord) -> Angles:
    pitch, yaw = section.angles
    return {"pitch": pitch, "yaw": yaw}


def status_text(state: Stack) -> str:
    """The status rows as one line per section."""
    lines = [
        "filename  position_mm  delta_to_next_mm  flags  "
        "transform(kind, mirrored)  deformation(methods)"
    ]
    for row in status_rows(state):
        position = f"{row['position_mm']:.3f} mm"
        if row["position_source"] == INITIAL:
            position += " (initial)"
        delta = row["delta_to_next_mm"]
        line = f"{row['id']}  {position}  {'-' if delta is None else f'{delta:.3f}'}"
        flags = _flags(row)
        if flags:
            line += f"  [{'; '.join(flags)}]"
        if row["transform"] is not None:
            line += f"  transform={row['transform'].get('kind')}"
            line += f" mirrored={row['transform'].get('mirrored', False)}"
        if row["deformation"] is not None:
            line += f"  deformation={' + '.join(row['deformation']['steps'])}"
        angles = row["cutting_angles_deg"]
        if angles is not None:
            line += f"  angles=pitch {angles['pitch']:.2f} yaw {angles['yaw']:.2f}"
        lines.append(line)
    return "\n".join(lines)


def _flags(row: StatusRow) -> list[str]:
    """A row's flags: flipped, rotated and damage (``damaged [CTX:left, OB]: torn``)."""
    flags: list[str] = []
    if row["flip"]:
        flags.append("flipped")
    if row["rotation_deg"]:
        flags.append(f"rotated {row['rotation_deg']}")
    note = row["damage_note"]
    if row["damaged"]:
        regions = row["damaged_regions"]
        head = "damaged" + (f" [{', '.join(regions)}]" if regions else "")
        flags.append(f"{head}: {note}" if note else head)
    elif note:
        flags.append(f"damage note: {note}")
    return flags
