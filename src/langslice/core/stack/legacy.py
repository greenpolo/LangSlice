"""The one-time reader of older saves: 0.3's ``state.json`` (format 10), files of format 11,
review snapshots without a format, 0.3's records (format 3, ``warp.ome.zarr``) and transforms
held as six numbers, read into today's form (keys it lacks dropped) and never written back in
their own."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from langslice.core.geometry.triangulation import PiecewiseAffine
from langslice.core.geometry.warp_fields import compose_forward, compose_inverse, mesh_fields
from langslice.core.jsonable import JsonValue
from langslice.core.stack.deformable_record import (
    DeformableRecord,
    FitReport,
    InverseGap,
    PlacementFacts,
    at_storage_precision,
    read_record_json,
)
from langslice.core.stack.deformation import FitFlag, FoldsFlag, OutsizedFlag, RegionFlag
from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace

OLD_STATE_VERSION = 10
OLD_STACK_VERSION = 11
OLD_RECORD_VERSION = 3
ANGLES_KEY = "cutting_angles_deg"
STEP_FACTS = ("method", "start", "note", "trace", "settings", "include", "exclude")
STEP_NAMES = {"fit_section": "section_image", "fit_atlas": "atlas_image"}
PLANE_DEFAULTS = {"atlas": "", "plane": "coronal", "position_mm": 0.0, "angles": [0.0, 0.0]}
OUTSIZED_NUMBERS = ("max_mm", "median_mm", "max_limit_mm", "median_limit_mm")
OLD_STORE = "warp.ome.zarr"
OLD_FIELDS = {
    "field": "coordinateTransformations/field/s0",
    "inverse": "coordinateTransformations/inverse_field/s0",
    "footprint": "footprint/s0",
}

Row = dict[str, Any]


def _object(value: object) -> Mapping[str, Any]:
    return cast("Mapping[str, Any]", value) if isinstance(value, Mapping) else {}


def whole_stack(data: Mapping[str, Any], job_folder: Path | None) -> dict[str, JsonValue]:
    """A whole stack in one JSON form (0.3's ``state.json``, a review snapshot) as format 12's:
    angles written once on the stack go onto each section."""
    shared = data.get(ANGLES_KEY)
    rows: list[Row] = []
    for given in data.get("slices") or ():
        row = dict(_object(given))
        if isinstance(shared, Mapping) and not isinstance(row.get(ANGLES_KEY), Mapping):
            row[ANGLES_KEY] = shared
        rows.append(section_row(row, job_folder))
    return Stack.model_validate({**data, "slices": rows}, extra="ignore").to_json()


def old_section(data: Mapping[str, Any], job_folder: Path) -> SectionRecord:
    """A ``section.json`` row of format 11 as today's section."""
    return SectionRecord.model_validate(section_row(data, job_folder), extra="ignore")


def section_row(data: Mapping[str, Any], job_folder: Path | None) -> Row:
    """A section's row of format 10 or 11 with today's nested forms; *job_folder* is where its
    deformation records are (None: name only its own)."""
    row = {key: value for key, value in data.items() if value is not None}
    if row.get("deformation"):
        row["deformation"] = _deformation(_object(row["deformation"]), job_folder)
    pairs = _object(row.get("landmarks")).get("pairs")
    if pairs:
        row["landmarks"] = {**row["landmarks"], "pairs": [_pair(_object(p)) for p in pairs]}
    else:
        row.pop("landmarks", None)
    row["images"] = {
        name: {**_object(entry), "source": _image_source(_object(_object(entry).get("source")))}
        for name, entry in _object(row.get("images")).items()
    }
    return row


def _pair(pair: Mapping[str, Any]) -> Row:
    plane = {k: v for k, v in _object(pair.get("plane")).items() if v is not None}
    ends = {end: _end(_object(pair.get(end))) for end in ("atlas", "section")}
    return {**pair, "plane": {**PLANE_DEFAULTS, **plane}, **ends}


def _end(end: Mapping[str, Any]) -> Row:
    """An endpoint as ``{picture, x, y}``, or the coordinates an older endpoint of picture 0
    held in its ``geometry``."""
    if "pixel_xy" not in end:
        return dict(end)
    geometry = _object(end.get("geometry"))
    given = {k: geometry[k] for k in ("file_px", "atlas_um", "off_plane_um") if k in geometry}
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
    """A deformation step as format 12 holds it; an older native fit's own keys become its
    settings, by the tools' names."""
    settings = dict(_object(given.get("settings")))
    if not isinstance(given.get("settings"), Mapping):
        settings = {STEP_NAMES.get(k, k): v for k, v in given.items() if k not in STEP_FACTS}
        if given.get("include"):
            settings["restrict_to"] = [*given["include"]]
    return {
        "method": str(given.get("method") or "deformation"),
        "start": "current" if given.get("start") == "current" else "linear",
        "settings": settings,
        "note": str(given.get("note") or ""),
    }


def _deformation(given: Mapping[str, Any], job_folder: Path | None) -> Row:
    held: Row = {
        **given,
        "steps": [step(_object(item)) for item in given.get("steps") or ()],
        "records": list(given.get("records") or _record_chain(given, job_folder)),
        "inverse_source": str(given.get("inverse_source") or ""),
    }
    if isinstance(given.get("summary"), Mapping):
        held["summary"] = _summary(_object(given["summary"]))
    warp = _object(given.get("landmark")) or {
        name.removeprefix("landmark_"): value
        for name, value in given.items()
        if name.startswith("landmark_")
    }
    held.pop("landmark", None)
    if warp.get("revision"):
        folds = _object(warp.get("folds"))
        triangles: list[list[str]] = [
            [str(i) for i in tri if not str(i).startswith("~")]
            for tri in folds.get("triangles") or ()
        ]
        fold = {"area_fraction": folds.get("area_fraction", 0.0), "triangles": triangles}
        held["landmark"] = {"revision": warp["revision"], "folds": fold if triangles else None}
    return held


def _record_chain(given: Mapping[str, Any], job_folder: Path | None) -> list[str]:
    """An older deformation's record folders: its own, then the parents each ``record.json``
    names."""
    record = given.get("record")
    if job_folder is None or not isinstance(record, str) or not record:
        return [str(given.get("key"))[:24]]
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


def _summary(given: Mapping[str, Any]) -> Row:
    held: Row = {
        "displacement_mm": _object(given.get("displacement_mm")) or {"max": 0.0, "median": 0.0},
        "fold_fraction": float(given.get("fold_fraction") or 0.0),
        "flags": [flag.to_json() for flag in _flags(given.get("flags"))],
    }
    if isinstance(given.get("step_displacement_mm"), Mapping):
        held["step_displacement_mm"] = given["step_displacement_mm"]
    return held


def _flags(given: object) -> list[FitFlag]:
    """Older flags, one entry per region, as one flag per code."""
    flags: list[FitFlag] = []
    regions: dict[str, list[str]] = {}
    for item in cast("list[object]", given) if isinstance(given, list) else []:
        flag = _object(item)
        code = str(flag.get("code"))
        if code == "FOLDS":
            flags.append(FoldsFlag(fold_fraction=float(flag.get("fold_fraction") or 0.0)))
        elif code == "DISPLACEMENT_OUTSIZED":
            numbers = {key: float(flag.get(key) or 0.0) for key in OUTSIZED_NUMBERS}
            flags.append(OutsizedFlag.model_validate(numbers))
        elif code in ("REGION_VANISHED", "REGION_FOLDED"):
            named = regions.setdefault(code, [])
            given_regions: list[object] = [*(flag.get("regions") or ())]
            for region in [*given_regions, flag.get("acronym") or flag.get("id")]:
                if region and str(region) not in named:
                    named.append(str(region))
    for code, named in regions.items():
        flags.append(RegionFlag.model_validate({"code": code, "regions": tuple(named)}))
    return flags


def old_record(folder: Path) -> DeformableRecord:
    """The record 0.3 saved in *folder* (format 3): its fields from ``warp.ome.zarr``, or its
    landmark mesh rebuilt and composed onto its parent; ``ValueError`` when unreadable."""
    meta = read_record_json(folder)
    try:
        placement, mm_per_px = PlacementFacts.model_validate(meta["placement"]).placement()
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
        placement,
        mm_per_px,
        at_storage_precision(forward),
        at_storage_precision(inverse),
        np.asarray(arrays["footprint"], dtype=bool),
        report,
        str(engine.get("name") or "deformation"),
        str(meta.get("inverse_source") or ""),
        facts,
    )


def _old_mesh(
    meta: Mapping[str, Any], engine: Mapping[str, Any], folder: Path, mm_per_px: float
) -> tuple[np.ndarray, np.ndarray]:
    mesh = _object(engine.get("native_parameters"))
    width, height = (int(v) for v in meta["section_size"])
    source = np.asarray(mesh["source_xy"], dtype=np.float64)
    target = np.asarray(mesh["target_xy"], dtype=np.float64)
    built = PiecewiseAffine(source, target)
    triangles = np.asarray(mesh["simplices"], dtype=np.int32)
    if not np.array_equal(built.simplices, triangles):
        built = PiecewiseAffine(source, target, triangles)
    fields = mesh_fields(built, (width, height), mm_per_px)
    forward, inverse = (part.astype(np.float32) for part in fields)
    if not meta.get("parent"):
        return forward, inverse
    below = old_record(folder.parent / str(meta["parent"]))
    return (
        compose_forward(forward, below.field_mm, mm_per_px),
        compose_inverse(inverse, below.inverse_field_mm, mm_per_px),
    )


def _old_arrays(store: Path) -> dict[str, np.ndarray]:
    """The fields (float32 ``(rows, cols, 2)`` ``(dx, dy)``) and footprint of 0.3's Zarr store."""
    import zarr

    if not (store / "zarr.json").exists():
        raise ValueError(f"{store} does not exist")
    root: Any = zarr.open_group(str(store), mode="r")
    members = {name for name, _ in root.members(max_depth=None)}
    held: dict[str, np.ndarray] = {}
    for name, path in OLD_FIELDS.items():
        if path in members:
            data = np.asarray(root[path][...])
            footprint = name == "footprint"
            held[name] = data if footprint else np.stack([data[1], data[0]], -1).astype(np.float32)
    return held


def anchored(state: Stack, workspace: Workspace) -> None:
    """Hold each transform written as six numbers ``[a, b, tx, c, d, ty]`` (0.3's, format 11's,
    a host's) as its anchoring, where it enters: the numbers are on the oriented preview render,
    relative to the section's first placement (centred on the plane's anatomy at true scale). A
    deformation fitted on the numbers stays applied; a section that cannot be placed keeps them.
    """
    from langslice.core.geometry.affine import pixel_center_map, turned
    from langslice.core.geometry.linear_placement import anchoring_of
    from langslice.core.maps.section_maps import physical_of, section_frame
    from langslice.core.sections.reading import prepared_size
    from langslice.core.sections.renders import PREVIEW_LONG_EDGE
    from langslice.core.stack.record_store import linear_key

    for record in state.slices:
        held = record.transform
        if held is None or held.params is None or len(held.params) != 6:
            continue
        before = linear_key(state, record)
        first = record.model_copy(update={"transform": None, "deformation": None})
        try:
            frame = section_frame(state, workspace, first)
        except (OSError, ValueError):
            continue
        working = workspace.working_size(record.id)[0]
        width, height = turned(
            prepared_size(working, max_long_edge=PREVIEW_LONG_EDGE), first.rotation_deg
        )
        a, b, tx, c, d, ty = (float(v) for v in held.params)
        six = np.array(
            [[a, b * width / height, tx * width], [c * height / width, d, ty * height], [0, 0, 1]]
        )
        to_fixed = pixel_center_map((width, height), frame.fixed_size)
        first_map = frame.placement.pixels_to_plane(frame.spacing_mm)
        planes = frame.placement.on(workspace.atlas)
        anchoring = anchoring_of(
            first_map @ to_fixed @ six @ np.linalg.inv(to_fixed), frame.fixed_size, planes
        )
        physical = held.physical or physical_of(
            anchoring, frame.fixed_size, frame.spacing_mm, planes
        )
        record.transform = held.model_copy(
            update={"fraction_to_plane_mm": anchoring, "params": None, "physical": physical}
        )
        if record.deformation is not None and record.deformation.linear_key == before:
            record.deformation = record.deformation.model_copy(
                update={"linear_key": linear_key(state, record)}
            )
