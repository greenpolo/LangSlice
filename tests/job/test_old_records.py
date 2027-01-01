"""A job folder LangSlice 0.3 left, its deformations a script's warp and a landmark warp composed
on it (record format 3, ``warp.ome.zarr``), opens and draws both as they were; an older
section's landmark pairs and landmark warp facts are read away."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import zarr

import langslice
from langslice.core.geometry.triangulation import PiecewiseAffine
from langslice.core.stack.deformable_record import FIELDS_FILE, RECORD_FILE
from langslice.core.stack.legacy import OLD_FIELDS, OLD_RECORD_VERSION, OLD_STORE, whole_stack
from langslice.core.stack.stack import Stack
from tests.job.test_old_job_folders import made_old
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTION = "s0.png"
MESH_CORNERS = np.array([[-0.1, -0.1], [1.1, -0.1], [-0.1, 1.1], [1.1, 1.1]])
"""0.3's landmark mesh corners, in fractions of the fixed image grid."""
SOURCE_FRACTIONS = np.array([[0.4, 0.4], [0.6, 0.45], [0.5, 0.6]])
MOVE_PX = np.array([3.0, 2.0])


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_old_store(folder: Path, arrays: dict[str, np.ndarray]) -> None:
    """The fields and footprint as 0.3's Zarr store held them: each field ``(2, rows, cols)``
    ``(dy, dx)``."""
    root = zarr.open_group(str(folder / OLD_STORE), mode="w")
    for name, data in arrays.items():
        held = data if name == "footprint" else np.stack([data[..., 1], data[..., 0]])
        root.create_array(OLD_FIELDS[name], data=held)


def old_mesh(size: tuple[int, int]) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """A landmark mesh as 0.3 stored it on a grid of *size*: its four corners and three landmarks
    on whole pixels moved by ``MOVE_PX``; and the landmarks' source and target pixels."""
    scale = np.asarray(size, dtype=np.float64)
    source = np.round(SOURCE_FRACTIONS * scale)
    target = source + MOVE_PX
    corners = MESH_CORNERS * scale - 0.5
    mesh = PiecewiseAffine(np.vstack([corners, source]), np.vstack([corners, target]))
    held = {
        "source_xy": mesh.source.tolist(),
        "target_xy": mesh.target.tolist(),
        "simplices": mesh.simplices.tolist(),
    }
    return held, source, target


def made_old_record(folder: Path, parent: str | None, mesh: dict[str, Any] | None = None) -> None:
    """*folder*'s record as 0.3 saved it: *mesh* over *parent* when given, else its whole
    fields."""
    meta = read(folder / RECORD_FILE)
    with np.load(folder / FIELDS_FILE) as arrays:
        held = {name: np.asarray(arrays[name]) for name in ("field", "inverse", "footprint")}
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
    held = {key: value for key, value in row.items() if key != "records"}
    return {**held, "record": record, "landmark_revision": "r", "landmark_folds": {}}


def test_a_script_warp_and_a_landmark_warp_on_it_open_from_0_3_and_draw_as_before() -> None:
    with slab_job(positions=POSITIONS, tasks=["transform", "nonlinear"]) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        written = job.write([section.deformation_from(section.native_xy(warp="linear") + 0.5)])
        assert written.ok, written
        script_warp = job.section(SECTION).native_xy()
        on_it = job.section(SECTION).native_xy() + 0.25
        assert job.write([section.deformation_from(on_it, initial_transform="current")]).ok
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
        height, width = script_warp.shape[:2]
        mesh, source, target = old_mesh((width, height))
        made_old_record(own, below.name, mesh)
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
            landmark_warp = opened.native_xy()
            for (x, y), (tx, ty) in zip(source.astype(int), target.astype(int), strict=True):
                assert np.allclose(landmark_warp[y, x], script_warp[ty, tx], atol=0.05)
            assert np.abs(landmark_warp - script_warp).max() > 0.5
            drawn = again.look(mode="overlay", sections=[SECTION])
            assert drawn.pictures


def test_an_older_section_s_pairs_and_landmark_warp_facts_are_read_away() -> None:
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
    assert "landmarks" not in section.to_json()
    assert section.deformation is not None and section.deformation.records == ("k",)
    assert "landmark" not in section.deformation.to_json()
