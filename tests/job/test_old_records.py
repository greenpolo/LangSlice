"""A job folder LangSlice 0.3 left, its deformations a script's warp and a landmark warp composed
on it (record format 3, ``warp.ome.zarr``), opens and draws both as they were."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import zarr

import langslice
from langslice.core.stack.deformable_record import FIELDS_FILE, RECORD_FILE
from langslice.core.stack.deformation import LandmarkWarp
from langslice.core.stack.landmarks import AtlasPoint, PairPlane, PicturePoint
from langslice.core.stack.legacy import OLD_FIELDS, OLD_RECORD_VERSION, OLD_STORE, whole_stack
from langslice.core.stack.stack import Stack
from tests.job.test_old_job_folders import made_old
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTION = "s0.png"
ENDS = [
    ((100.0, 100.0), (104.0, 102.0)),
    ((200.0, 120.0), (198.0, 123.0)),
    ((160.0, 150.0), (162.0, 154.0)),
]


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_old_store(folder: Path, arrays: dict[str, np.ndarray]) -> None:
    """The fields and footprint as 0.3's Zarr store held them: each field ``(2, rows, cols)``
    ``(dy, dx)``."""
    root = zarr.open_group(str(folder / OLD_STORE), mode="w")
    for name, data in arrays.items():
        held = data if name == "footprint" else np.stack([data[..., 1], data[..., 0]])
        root.create_array(OLD_FIELDS[name], data=held)


def made_old_record(folder: Path, parent: str | None) -> None:
    """*folder*'s record as 0.3 saved it: a landmark mesh over *parent* when its maker kept the
    mesh, else its whole fields."""
    meta = read(folder / RECORD_FILE)
    with np.load(folder / FIELDS_FILE) as arrays:
        held = {name: np.asarray(arrays[name]) for name in ("field", "inverse", "footprint")}
    mesh = meta["facts"].get("mesh")
    height, width = held["field"].shape[:2]
    old = {
        "version": OLD_RECORD_VERSION,
        "placement": meta["placement"],
        "section_size": [width, height],
        "parent": parent,
        "fields": "landmark_mesh" if mesh else "section_grid",
        "engine": {"name": meta["method"], "native_parameters": mesh or {}},
        "diagnostics": {
            "fold_fraction": meta["report"]["fold_fraction"],
            "flags": [],
            "inverse_consistency_mm": meta["report"]["inverse_consistency_mm"],
        },
        "inverse_source": meta["inverse_source"],
        "provenance": {"tool": meta["method"]},
    }
    write_old_store(folder, {"footprint": held["footprint"]} if mesh else held)
    (folder / FIELDS_FILE).unlink()
    (folder / RECORD_FILE).write_text(json.dumps(old), encoding="utf-8")


def old_deformation(row: dict[str, Any], record: str) -> dict[str, Any]:
    """A deformation as 0.3's ``state.json`` held it: its record's folder by path, its landmark
    warp's facts flattened onto it."""
    held = {key: value for key, value in row.items() if key not in ("records", "landmark")}
    held["record"] = record
    for name, value in (row.get("landmark") or {}).items():
        held[f"landmark_{name}"] = value
    return held


def test_a_script_warp_and_a_landmark_warp_on_it_open_from_0_3_and_draw_as_before() -> None:
    with slab_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        written = job.write([section.deformation_from(section.native_xy(warp="linear") + 0.5)])
        assert written.ok, written
        script_warp = job.section(SECTION).native_xy()
        picture = job.look(mode="overlay", sections=[SECTION])["pictures"][0]["id"]
        pairs = [
            {
                "atlas": {"picture": picture, "x": atlas[0], "y": atlas[1]},
                "section": {"picture": picture, "x": end[0], "y": end[1]},
            }
            for atlas, end in ENDS
        ]
        assert job.set_landmarks(section=SECTION, pairs=pairs, view=False)["status"] == "ok"
        assert job.landmark_triangulation(section=SECTION)["status"] == "ok"
        landmark_warp = job.section(SECTION).native_xy()
        held = job.section(SECTION).deformation
        assert held is not None and len(held.records) == 2
        folder = Path(job.folder)
        own, below = (
            next(path for path in folder.rglob(key[:24]) if path.is_dir()) for key in held.records
        )
        job.close()
        copied = folder.parent / "copied"
        shutil.copytree(folder, copied)
        own, below = (copied / path.relative_to(folder) for path in (own, below))
        made_old_record(below, None)
        made_old_record(own, below.name)
        old = made_old(copied)
        state = read(old)
        for row in state["slices"]:
            if row["id"] == SECTION:
                row["deformation"] = old_deformation(
                    row["deformation"], own.relative_to(copied).as_posix()
                )
        old.write_text(json.dumps(state), encoding="utf-8")
        with langslice.open_job(copied) as again:
            opened = again.section(SECTION)
            assert opened.deformation is not None
            assert opened.deformation.records == (own.name, below.name)
            assert np.abs(opened.native_xy() - landmark_warp).max() < 0.05
            assert np.abs(opened.native_xy() - script_warp).max() > 0.5
            drawn = again.look(mode="overlay", sections=[SECTION])
            assert drawn["status"] == "ok" and drawn["pictures"]


def test_an_older_pair_and_landmark_warp_read_as_today_s() -> None:
    old_end = {"canonical_xy": [1, 2], "registration_context": {}, "geometry": {"size": [4, 4]}}
    plane = {"atlas": "x", "plane": "coronal", "position_mm": 5, "angles": [0, 0]}
    pair = {
        "id": "L1",
        "atlas": {**old_end, "picture": 0, "pixel_xy": [1, 2], "geometry": {"atlas_um": [1, 2, 3]}},
        "atlas_native_xy": [1, 2],
        "section": {**old_end, "picture": 4, "pixel_xy": [10, 20.5]},
        "section_fraction_xy": [0.25, 0.75],
        "plane": plane,
        "stale": True,
    }
    row = {
        "id": "a.tif",
        "index_corrected": 0,
        "landmarks": {"next_id": 2, "pairs": [pair]},
        "deformation": {
            "key": "k",
            "linear_key": "l",
            "steps": [{"method": "landmark_triangulation"}],
            "records": ["k"],
            "landmark": {
                "revision": "r",
                "pairs": {"L1": "d"},
                "folds": {},
                "baseline_key": None,
                "baseline_steps": [],
            },
        },
    }
    section = Stack.from_json(whole_stack({"slices": [row]}, None)).slices[0]
    assert section.pairs[0].atlas == AtlasPoint(atlas_um=(1, 2, 3))
    assert section.pairs[0].section == PicturePoint(picture=4, x=10, y=20.5)
    assert section.pairs[0].plane == PairPlane.model_validate(plane)
    assert section.deformation is not None
    assert section.deformation.landmark == LandmarkWarp(revision="r")
