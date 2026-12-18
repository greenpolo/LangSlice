"""The status table: one row per section, as data for the doors.

Not a picture: the rows every write answers with, ``status`` returns whole, and
the opening and the job statement print as text (:func:`status_text`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langslice.core.jsonable import JsonObject
from langslice.core.stack.affine import StoredAffine
from langslice.core.stack.deformation import DeformationRef
from langslice.core.stack.section import INITIAL, SectionRecord
from langslice.core.stack.stack import Stack

PER_SECTION = "per section"


_STEP_FACTS = ("method", "start", "note", "trace", "settings", "include", "exclude")
_STEP_NAMES = {"fit_section": "section_image", "fit_atlas": "atlas_image"}


def step_method(step: JsonObject) -> str:
    """The method a deformation step names, else ``trace_borders`` (traced) or ``fireants_syn``."""
    method = step.get("method")
    if method:
        return str(method)
    return "trace_borders" if step.get("trace") else "fireants_syn"


def step_settings(step: JsonObject) -> dict[str, Any]:
    """A step's settings by the tools' names: a script's as given, or a native fit's own."""
    given = step.get("settings")
    if isinstance(given, Mapping):
        return dict(given)
    out: dict[str, Any] = {
        _STEP_NAMES.get(key, key): value for key, value in step.items() if key not in _STEP_FACTS
    }
    include = step.get("include")
    if include and isinstance(include, Sequence):
        out["restrict_to"] = list(include)
    return out


def deformation_entry(deformation: DeformationRef | None) -> dict[str, Any] | None:
    """What a status row says of a deformation; None without one.

    ``method`` and ``settings`` are the last step's, ``steps`` every step's
    method, first first.
    """
    if deformation is None:
        return None
    steps = deformation.steps
    if not steps:
        return {"method": "unknown", "steps": [], "settings": {}}
    return {
        "method": step_method(steps[-1]),
        "steps": [step_method(s) for s in steps],
        "settings": step_settings(steps[-1]),
    }


def transform_entry(transform: StoredAffine | None) -> dict[str, Any] | None:
    """What a status row says of a transform; None without one.

    ``kind``, the affine parameters (``rotation_deg``, ``scale_x``, ``scale_y``, ``shear``,
    ``translate_x_mm``, ``translate_y_mm``, ``pivot``) and ``mirrored``.
    """
    if transform is None:
        return None
    entry: dict[str, Any] = {"kind": transform.kind}
    if transform.physical is not None:
        entry.update(transform.physical.to_json())
    if transform.mirrored is not None:
        entry["mirrored"] = transform.mirrored
    return entry


def angles_dict(section: SectionRecord) -> dict[str, float]:
    """A row's ``cutting_angles_deg``: the section's ``{"pitch", "yaw"}``."""
    pitch, yaw = section.angles
    return {"pitch": pitch, "yaw": yaw}


def stack_angles_entry(state: Stack) -> dict[str, float] | str:
    """A status reply's ``cutting_angles_deg``: ``{"pitch", "yaw"}``, or :data:`PER_SECTION`."""
    if state.mixed_angles:
        return PER_SECTION
    pitch, yaw = state.stack_angles
    return {"pitch": pitch, "yaw": yaw}


def status_rows(state: Stack) -> list[dict[str, Any]]:
    """One row per section in corrected order, as data only: no verdict.

    ``position_source`` says who set ``position_mm``: ``initial`` (the job's
    start and spacing), ``input`` (the host) or ``written`` (a tool or a
    script). ``delta_to_next_mm`` is the signed distance to the next section in
    corrected order, null for the last. ``damaged_regions`` are the marked
    regions (``damaged``: it has some); a ``damage_note`` may stand alone. When
    the sections' cutting angles differ, each row also carries its own
    ``cutting_angles_deg``. A section with landmark pairs carries
    ``landmarks``: their ``total``, ``pending`` (not in the landmark warp
    applied now) and ``stale`` (placed against another atlas plane) counts. A
    section with layers carries ``layers`` (name, kind, frame and tool of each).
    """
    from langslice.core.geometry.landmarks import landmark_counts

    ordered = state.in_order()
    mixed = state.mixed_angles
    rows: list[dict[str, Any]] = []
    following = [*ordered[1:], None]
    for section, after in zip(ordered, following, strict=True):
        delta: float | None = None
        if after is not None:
            delta = round(after.position_mm - section.position_mm, 3)
        rows.append(
            {
                "id": section.id,
                "position_mm": round(section.position_mm, 3),
                "position_source": section.position_source,
                "delta_to_next_mm": delta,
                "flip": section.flip,
                "rotation_deg": section.rotation_deg,
                **({"cutting_angles_deg": angles_dict(section)} if mixed else {}),
                "damaged": section.damaged,
                "damaged_regions": list(section.damaged_regions),
                "damage_note": section.damage_note,
                "transform": transform_entry(section.transform),
                **(
                    {"deformation": deformation_entry(section.deformation)}
                    if section.deformation
                    else {}
                ),
                **({"landmarks": counts} if (counts := landmark_counts(state, section)) else {}),
                **(
                    {
                        "layers": [
                            {
                                "name": ref.name,
                                "kind": ref.kind,
                                "frame": ref.frame,
                                "tool": ref.tool,
                            }
                            for ref in section.layers
                        ]
                    }
                    if section.layers
                    else {}
                ),
                "caveats": list(section.caveats),
            }
        )
    return rows


ROW_FIELDS: tuple[str, ...] = (
    "id",
    "position_mm",
    "position_source",
    "delta_to_next_mm",
    "flip",
    "rotation_deg",
    "cutting_angles_deg",
    "damaged",
    "damaged_regions",
    "damage_note",
    "transform",
    "deformation",
    "landmarks",
    "caveats",
    "damage_by_user",
    "registration",
)
ROW_DEFAULTS: dict[str, Any] = {
    "caveats": [],
    "damaged_regions": [],
    "damage_by_user": False,
}
ROW_KEYS: tuple[str, ...] = ("rows", "changed")


def uniform_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows with every :data:`ROW_FIELDS` field, null or default if missing, then any others.

    One schema for every row, so a script can read any field of any row.
    """
    extra = list(dict.fromkeys(key for row in rows for key in row if key not in ROW_FIELDS))

    def filled(row: dict[str, Any], key: str) -> Any:
        if key in row:
            return row[key]
        default = ROW_DEFAULTS.get(key)
        return list(default) if isinstance(default, list) else default

    return [
        {**{key: filled(row, key) for key in ROW_FIELDS}, **{key: row.get(key) for key in extra}}
        for row in rows
    ]


def with_uniform_rows(reply: Any) -> Any:
    """A tool reply with its status rows (:data:`ROW_KEYS`) made uniform; anything else as it is."""
    if not isinstance(reply, dict):
        return reply
    return {
        key: uniform_rows(value) if key in ROW_KEYS and _status_rows(value) else value
        for key, value in reply.items()
    }


def _status_rows(value: Any) -> bool:
    """Whether *value* is a list of status rows."""
    fields = {*ROW_FIELDS, "layers"}
    return isinstance(value, list) and all(
        isinstance(row, dict) and set(row) <= fields for row in value
    )


def compact_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows without their null and empty fields, for a tool payload: absent means null."""
    return [{k: v for k, v in row.items() if v is not None and v != [] and v != ""} for row in rows]


def status_text(state: Stack) -> str:
    """The status rows as one line per section."""
    lines = [
        "filename  position_mm  delta_to_next_mm  flags  "
        "transform(kind, mirrored)  deformation(methods)"
    ]
    for row in status_rows(state):
        flags: list[str] = []
        if row["flip"]:
            flags.append("flipped")
        if row["rotation_deg"]:
            flags.append(f"rotated {row['rotation_deg']}")
        if row["damaged"]:
            flags.append(_damage_flag(row["damaged_regions"], row["damage_note"]))
        elif row["damage_note"]:
            flags.append(f"damage note: {row['damage_note']}")
        flags.extend(row["caveats"])
        position = f"{row['position_mm']:.3f} mm"
        if row["position_source"] == INITIAL:
            position += " (initial)"
        delta = "-" if row["delta_to_next_mm"] is None else f"{row['delta_to_next_mm']:.3f}"
        transform = ""
        held = row["transform"]
        if held:
            transform = f"  transform={held.get('kind')}"
            if held.get("mirrored") is not None:
                transform += f" mirrored={bool(held['mirrored'])}"
        if row.get("deformation"):
            transform += f"  deformation={' + '.join(row['deformation']['steps'])}"
        if "cutting_angles_deg" in row:
            angles = row["cutting_angles_deg"]
            transform += f"  angles=pitch {angles['pitch']:.2f} yaw {angles['yaw']:.2f}"
        lines.append(
            f"{row['id']}  {position}  {delta}"
            + (f"  [{'; '.join(flags)}]" if flags else "")
            + transform
        )
    return "\n".join(lines)


def _damage_flag(regions: list[str], note: str) -> str:
    """``damaged [CTX:left, OB]: torn``: the word, its regions in brackets, then its note."""
    head = "damaged" + (f" [{', '.join(regions)}]" if regions else "")
    return f"{head}: {note}" if note else head
