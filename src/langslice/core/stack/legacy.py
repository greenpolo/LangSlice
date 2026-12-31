"""The one-time reader of what older LangSlice versions saved: LangSlice 0.3's ``state.json``
(format 10), the ``stack.json`` and ``section.json`` files of format 11, a review snapshot
saved without a format, and 0.3's deformation records (format 3, ``warp.ome.zarr``).

Each is read into today's form (format 12, record format 4) and never written back in its
own. The conversions are idempotent: a row already in today's form comes back as it was.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np

from langslice.core.geometry.triangulation import PiecewiseAffine
from langslice.core.geometry.warp_fields import compose_forward, compose_inverse, mesh_fields
from langslice.core.jsonable import JsonValue
from langslice.core.stack.deformable_record import (
    DeformableRecord,
    FitReport,
    InverseGap,
    at_storage_precision,
    placement_from_json,
    read_record_json,
)
from langslice.core.stack.deformation import FoldsFlag, OutsizedFlag, RegionFlag

OLD_STATE_VERSION = 10
OLD_STACK_VERSION = 11
OLD_RECORD_VERSION = 3
ANGLES_KEY = "cutting_angles_deg"
LANDMARK_PREFIX = "landmark_"
STACK_KEYS = ("atlas", "plane", "interval_breaks", "notes", "submitted")
SECTION_KEYS = (
    "id",
    "index_corrected",
    "flip",
    "rotation_deg",
    "damaged_regions",
    "damage_note",
    "position_mm",
    "position_source",
    "transform",
    "deformation",
    "landmarks",
    "images",
    ANGLES_KEY,
)
AFFINE_KEYS = ("kind", "fraction_to_plane_mm", "params", "physical", "calibration", "note")
PHYSICAL_KEYS = (
    "rotation_deg",
    "scale_x",
    "scale_y",
    "translate_x_mm",
    "translate_y_mm",
    "shear",
    "pivot",
)
STEP_FACTS = ("method", "start", "note", "trace", "settings", "include", "exclude")
STEP_NAMES = {"fit_section": "section_image", "fit_atlas": "atlas_image"}
PAIR_KEYS = ("id", "atlas_native_xy", "section_fraction_xy")
PLANE_KEYS = ("atlas", "plane", "position_mm", "angles")
PLANE_DEFAULTS = {"atlas": "", "plane": "coronal", "position_mm": 0.0, "angles": [0.0, 0.0]}
COORDINATE_KEYS = ("file_px", "atlas_um", "off_plane_um")
OLD_STORE = "warp.ome.zarr"
OLD_FIELDS = {
    "field": "coordinateTransformations/field/s0",
    "inverse": "coordinateTransformations/inverse_field/s0",
    "footprint": "footprint/s0",
}

Row = dict[str, Any]


def _kept(data: Mapping[str, Any], keys: tuple[str, ...]) -> Row:
    return {key: data[key] for key in keys if key in data and data[key] is not None}


def _object(value: object) -> Mapping[str, Any]:
    return cast("Mapping[str, Any]", value) if isinstance(value, Mapping) else {}


def stack_fields(data: Mapping[str, Any]) -> Row:
    """``stack.json``'s fields of format 11 or 12 as format 12 holds them (no sections)."""
    return _kept(data, (*STACK_KEYS, "sections"))


def whole_stack(data: Mapping[str, Any], job_folder: Path | None) -> Row:
    """A whole stack in one JSON form (0.3's ``state.json``, a review snapshot) as format 12's
    stack with its ``slices``: the angles written once on the stack go onto each section."""
    shared = data.get(ANGLES_KEY)
    rows: list[Row] = []
    for given in data.get("slices") or []:
        row = dict(_object(given))
        if isinstance(shared, Mapping) and not isinstance(row.get(ANGLES_KEY), Mapping):
            row[ANGLES_KEY] = shared
        rows.append(section_row(row, job_folder))
    return {**_kept(data, STACK_KEYS), "slices": rows}


def section_row(data: Mapping[str, Any], job_folder: Path | None) -> Row:
    """A section's row of format 10, 11 or 12 as format 12 holds it; *job_folder* is where its
    deformation records are (None: name only its own)."""
    row = _kept(data, SECTION_KEYS)
    transform = _object(row.get("transform"))
    if transform:
        affine = _kept(transform, AFFINE_KEYS)
        if "physical" in affine:
            affine["physical"] = _kept(_object(affine["physical"]), PHYSICAL_KEYS)
        if "calibration" in affine:
            affine["calibration"] = _kept(
                _object(affine["calibration"]), ("section_um_per_px", "source")
            )
        row["transform"] = affine
    if row.get("deformation"):
        row["deformation"] = _deformation(_object(row["deformation"]), job_folder)
    landmarks = _object(row.get("landmarks"))
    if landmarks.get("pairs"):
        row["landmarks"] = {
            "next_id": landmarks.get("next_id", 1),
            "pairs": [_pair(_object(pair)) for pair in landmarks["pairs"]],
        }
    else:
        row.pop("landmarks", None)
    row["images"] = {
        name: {**_object(entry), "source": _image_source(_object(_object(entry).get("source")))}
        for name, entry in _object(row.get("images")).items()
    }
    for name, entry in row["images"].items():
        row["images"][name] = _kept(entry, ("source", "file", "digest", "made"))
    return row


def _pair(pair: Mapping[str, Any]) -> Row:
    held = _kept(pair, PAIR_KEYS)
    held["plane"] = {**PLANE_DEFAULTS, **_kept(_object(pair.get("plane")), PLANE_KEYS)}
    for end in ("atlas", "section"):
        held[end] = _endpoint(_object(pair.get(end)))
    return held


def _endpoint(end: Mapping[str, Any]) -> Row:
    """An endpoint as format 12 holds it: ``{picture, x, y}``, or the coordinates it was given
    in (an older endpoint, picture 0, held them in its ``geometry``)."""
    if "pixel_xy" not in end:
        return dict(end)
    given = _kept(_object(end.get("geometry")), COORDINATE_KEYS)
    if end.get("picture") or not given:
        x, y = end["pixel_xy"]
        return {"picture": end.get("picture", 0), "x": x, "y": y}
    return given


def _image_source(source: Mapping[str, Any]) -> Row:
    if "made_by" in source:
        return dict(source)
    if "recipe" in source:
        return {"made_by": "recipe", "recipe": source["recipe"]}
    if "script" in source:
        return {"made_by": "script", "note": str(source["script"] or "")}
    return {"made_by": "opening", "look": source.get("opening")}


def step(given: Mapping[str, Any]) -> Row:
    """A deformation step as format 12 holds it: its method, start, settings (a native fit's
    own keys, by the tools' names) and note."""
    settings = given.get("settings")
    if not isinstance(settings, Mapping):
        settings = {
            STEP_NAMES.get(key, key): value for key, value in given.items() if key not in STEP_FACTS
        }
        include = given.get("include")
        if include:
            settings["restrict_to"] = list(include)
    return {
        "method": str(given.get("method") or "deformation"),
        "start": "current" if given.get("start") == "current" else "linear",
        "settings": dict(settings),
        "note": str(given.get("note") or ""),
    }


def _deformation(given: Mapping[str, Any], job_folder: Path | None) -> Row:
    key = str(given.get("key"))
    held: Row = {
        "key": key,
        "linear_key": given.get("linear_key"),
        "steps": [step(_object(item)) for item in given.get("steps") or []],
        "records": list(given.get("records") or _record_chain(given, job_folder)),
        "inverse_source": str(given.get("inverse_source") or ""),
    }
    numbers = given.get("summary")
    if isinstance(numbers, Mapping):
        held["summary"] = summary(cast("Mapping[str, Any]", numbers))
    warp = _object(given.get("landmark")) or {
        name[len(LANDMARK_PREFIX) :]: value
        for name, value in given.items()
        if name.startswith(LANDMARK_PREFIX)
    }
    if warp.get("revision"):
        folds = _object(warp.get("folds"))
        triangles = [
            [str(i) for i in tri if not str(i).startswith("~")]
            for tri in folds.get("triangles") or []
        ]
        held["landmark"] = {
            "revision": warp["revision"],
            "folds": {"area_fraction": folds.get("area_fraction", 0.0), "triangles": triangles}
            if triangles
            else None,
        }
    return held


def _record_chain(given: Mapping[str, Any], job_folder: Path | None) -> list[str]:
    """The record folders an older deformation names, its own first, then the parents each
    ``record.json`` names."""
    own = str(given.get("key"))[:24]
    record = given.get("record")
    if job_folder is None or not isinstance(record, str) or not record:
        return [own]
    folder = job_folder / record
    chain = [folder.name]
    while True:
        try:
            parent = read_record_json(folder).get("parent")
        except ValueError:
            return chain
        if not isinstance(parent, str) or not parent or parent in chain:
            return chain
        chain.append(parent)
        folder = folder.parent / parent


def summary(given: Mapping[str, Any]) -> Row:
    """A deformation's numbers as :class:`FitSummary` holds them."""
    held: Row = {
        "displacement_mm": _object(given.get("displacement_mm")) or {"max": 0.0, "median": 0.0},
        "fold_fraction": float(given.get("fold_fraction") or 0.0),
        "flags": [flag.to_json() for flag in _flags(given.get("flags") or [])],
    }
    if isinstance(given.get("step_displacement_mm"), Mapping):
        held["step_displacement_mm"] = given["step_displacement_mm"]
    return held


def _flags(given: object) -> list[FoldsFlag | OutsizedFlag | RegionFlag]:
    """Older flags, one entry per region or per code, as one flag per code."""
    flags: list[FoldsFlag | OutsizedFlag | RegionFlag] = []
    regions: dict[str, list[str]] = {}
    for item in given if isinstance(given, list) else []:
        flag = _object(item)
        code = str(flag.get("code"))
        if code == "FOLDS":
            flags.append(FoldsFlag(fold_fraction=float(flag.get("fold_fraction") or 0.0)))
        elif code == "DISPLACEMENT_OUTSIZED":
            numbers = ("max_mm", "median_mm", "max_limit_mm", "median_limit_mm")
            flags.append(
                OutsizedFlag.model_validate({key: float(flag.get(key) or 0.0) for key in numbers})
            )
        elif code in ("REGION_VANISHED", "REGION_FOLDED"):
            named = regions.setdefault(code, [])
            for region in [*(flag.get("regions") or []), flag.get("acronym") or flag.get("id")]:
                if region and str(region) not in named:
                    named.append(str(region))
    for code, named in regions.items():
        flags.append(RegionFlag.model_validate({"code": code, "regions": tuple(named)}))
    return flags


def old_record(folder: Path) -> DeformableRecord:
    """The deformation record 0.3 saved in *folder* (record format 3): its whole fields from
    ``warp.ome.zarr``, or a landmark mesh's rebuilt and composed onto its parent; ``ValueError``
    when it cannot be read."""
    meta = read_record_json(folder)
    try:
        placement, mm_per_px = placement_from_json(meta["placement"])
        arrays = _old_arrays(folder / OLD_STORE)
        engine = _object(meta.get("engine"))
        kind = meta.get("fields")
        if kind == "section_grid":
            forward, inverse = arrays["field"], arrays["inverse"]
        elif kind == "landmark_mesh":
            forward, inverse = _old_mesh(meta, engine, folder, mm_per_px)
        else:
            raise ValueError(f"fields {kind!r} are not read")
        diagnostics = _object(meta.get("diagnostics"))
        gap = _object(diagnostics.get("inverse_consistency_mm"))
        report = FitReport(
            fold_fraction=float(diagnostics.get("fold_fraction") or 0.0),
            flags=tuple(_flags(diagnostics.get("flags"))),
            inverse_consistency_mm=InverseGap(
                p99=float(gap.get("p99") or 0.0), max=float(gap.get("max") or 0.0)
            ),
        )
        facts = cast("dict[str, JsonValue]", json.loads(json.dumps(meta.get("provenance") or {})))
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{folder}: {exc}") from exc
    return DeformableRecord(
        placement=placement,
        mm_per_px=mm_per_px,
        field_mm=at_storage_precision(forward),
        inverse_field_mm=at_storage_precision(inverse),
        footprint=np.asarray(arrays["footprint"], dtype=bool),
        report=report,
        method=str(engine.get("name") or "deformation"),
        inverse_source=str(meta.get("inverse_source") or ""),
        facts=facts,
    )


def _old_mesh(
    meta: Mapping[str, Any], engine: Mapping[str, Any], folder: Path, mm_per_px: float
) -> tuple[np.ndarray, np.ndarray]:
    mesh = _object(engine.get("native_parameters"))
    width, height = (int(v) for v in meta["section_size"])
    source = np.asarray(mesh["source_xy"], dtype=np.float64)
    target = np.asarray(mesh["target_xy"], dtype=np.float64)
    triangles = np.asarray(mesh["simplices"], dtype=np.int32)
    built = PiecewiseAffine(source, target)
    if not np.array_equal(built.simplices, triangles):
        built = PiecewiseAffine(source, target, triangles)
    forward, inverse = (
        part.astype(np.float32) for part in mesh_fields(built, (width, height), mm_per_px)
    )
    parent = meta.get("parent")
    if not parent:
        return forward, inverse
    below = old_record(folder.parent / str(parent))
    return (
        compose_forward(forward, below.field_mm, mm_per_px),
        compose_inverse(inverse, below.inverse_field_mm, mm_per_px),
    )


def _old_arrays(store: Path) -> dict[str, np.ndarray]:
    """The fields (float32 ``(rows, cols, 2)`` ``(dx, dy)``) and footprint of an older record's
    Zarr store, by name; ``ValueError`` without one."""
    import zarr

    if not (store / "zarr.json").exists():
        raise ValueError(f"{store} does not exist")
    root: Any = zarr.open_group(str(store), mode="r")
    members = {name for name, _ in root.members(max_depth=None)}
    held: dict[str, np.ndarray] = {}
    for name, path in OLD_FIELDS.items():
        if path not in members:
            continue
        data = np.asarray(root[path][...])
        if name == "footprint":
            held[name] = data
        else:
            held[name] = np.stack([data[1], data[0]], axis=-1).astype(np.float32)
    return held
