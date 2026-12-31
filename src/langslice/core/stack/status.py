"""The status table: one row per section, as data ``status`` returns, and as text for the
opening and the job statement (:func:`status_text`)."""

from __future__ import annotations

from typing import Literal, TypedDict

from langslice.core.jsonable import JsonValue
from langslice.core.stack.affine import StoredAffine
from langslice.core.stack.deformation import DeformationRef
from langslice.core.stack.landmarks import stale
from langslice.core.stack.section import INITIAL, PositionSource, SectionRecord
from langslice.core.stack.stack import Stack

PER_SECTION: Literal["per section"] = "per section"
AFFINE_NUMBERS = ("rotation_deg", "scale_x", "scale_y", "shear", "translate_x_mm", "translate_y_mm")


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
    physical = transform.physical
    if physical is not None:
        for name in AFFINE_NUMBERS:
            value = getattr(physical, name)
            if value is not None:
                row[name] = float(value)
        if physical.pivot is not None:
            row["pivot"] = [float(v) for v in physical.pivot]
    return row


def _deformation(deformation: DeformationRef | None) -> DeformationRow | None:
    if deformation is None:
        return None
    steps = [step.method for step in deformation.steps]
    last = deformation.steps[-1] if deformation.steps else None
    method, settings = ("unknown", {}) if last is None else (last.method, dict(last.settings))
    return {"method": method, "steps": steps, "settings": settings}


def _landmarks(state: Stack, section: SectionRecord) -> LandmarkCounts | None:
    pairs = section.pairs
    if not pairs:
        return None
    return {"total": len(pairs), "stale": sum(stale(state, section, pair) for pair in pairs)}


def status_rows(state: Stack, host_damaged: frozenset[str] = frozenset()) -> list[StatusRow]:
    """One row per section in corrected order: ``position_source`` says who set the position,
    ``delta_to_next_mm`` is the signed gap to the next (null for the last), ``damage_by_user``
    that the user gave the section damage (*host_damaged*), and ``cutting_angles_deg`` its own
    angles when the sections' differ (else null)."""
    ordered = state.in_order()
    mixed = state.mixed_angles
    rows: list[StatusRow] = []
    for section, after in zip(ordered, [*ordered[1:], None], strict=True):
        pitch, yaw = section.angles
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
                "cutting_angles_deg": {"pitch": pitch, "yaw": yaw} if mixed else None,
                "damaged": section.damaged,
                "damaged_regions": list(section.damaged_regions),
                "damage_note": section.damage_note,
                "damage_by_user": section.id in host_damaged,
                "transform": _transform(section.transform),
                "deformation": _deformation(section.deformation),
                "landmarks": _landmarks(state, section),
            }
        )
    return rows


def status_text(state: Stack) -> str:
    """The status rows as one line per section."""
    lines = ["filename  position_mm  delta_to_next_mm  flags  transform(kind, mirrored)  "]
    lines[0] += "deformation(methods)"
    for row in status_rows(state):
        initial = " (initial)" if row["position_source"] == INITIAL else ""
        delta = row["delta_to_next_mm"]
        line = f"{row['id']}  {row['position_mm']:.3f} mm{initial}  "
        line += "-" if delta is None else f"{delta:.3f}"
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
    flags = ["flipped"] if row["flip"] else []
    if row["rotation_deg"]:
        flags.append(f"rotated {row['rotation_deg']}")
    note, regions = row["damage_note"], row["damaged_regions"]
    head = "damaged" + (f" [{', '.join(regions)}]" if regions else "")
    if row["damaged"]:
        flags.append(f"{head}: {note}" if note else head)
    elif note:
        flags.append(f"damage note: {note}")
    return flags
