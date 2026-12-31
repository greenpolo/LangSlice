"""The laws of the export and import frames that past fixes restored.

A registration leaves LangSlice as QuickNII and VisuAlign anchorings, an ABBA
project, a DMC-BrainMap folder or an ITK transform, and comes back as an
anchoring. Each test states what must hold between two of those frames for
every placement and names the fix whose bug it would have caught. The jobs
stand on :class:`AllenGrid`, which has the Allen atlas's name and grid and
none of its anatomy.
"""

from __future__ import annotations

import json
import math
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import SimpleITK as sitk
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.maps import itk
from langslice.core.maps.section_maps import section_frame
from langslice.job.exports.abba import abba_placement, atlas_um_to_world, rotations
from langslice.job.exports.dmc_brainmap import dmc_depth, dmc_frame, dmc_placement
from langslice.job.exports.quint import (
    anchoring_from_pixel_map,
    atlas_um_to_quicknii_points,
    from_target_grid,
    markers_on_anchoring,
    perpendicular_anchoring,
    quicknii_points_to_atlas_um,
    to_target_grid,
)
from langslice.job.imports.placements import import_placements
from langslice.verbs.handle import opened_behind
from tests.placing import adjusted, from_params
from tests.slab_job import POSITIONS, slab_job

SECTIONS = list(POSITIONS)
OK = "ok"
FEW = settings(max_examples=8, deadline=None, suppress_health_check=list(HealthCheck))
SOME = settings(max_examples=40, deadline=None)
QUICKNII_TARGET_UM = 25.0
ONE_PIXEL_LEVER_UM = 8.0
FRONT_EXTENSION_PLANES = 14
QUICKNII_ORIGIN_ENDS = "lpi"
QUICKNII_AXES = ("lr", "ap", "si")
AXIS_ENDS = ("ap", "si", "lr")
ORIENTATIONS = [
    "".join(AXIS_ENDS[axis][(ends >> axis) & 1] for axis in order)
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    for ends in range(8)
]


class AllenGrid:
    """A stand-in for BrainGlobe's Allen mouse atlas at 100 um: its name,
    orientation, shape and voxel size, around one block of one region."""

    atlas_name = "allen_mouse_100um"
    orientation = "asr"
    resolution = (100.0, 100.0, 100.0)
    shape = (132, 80, 114)
    metadata = {"species": "mouse"}

    def __init__(self) -> None:
        self.annotation = np.zeros(self.shape, dtype=np.int32)
        self.annotation[4:-4, 6:-6, 8:-8] = 2
        self.template = np.where(self.annotation > 0, 100.0, 0.0).astype(np.float32)
        self.reference = self.template
        self.structures = {
            uid: {
                "id": uid,
                "acronym": name,
                "name": name,
                "structure_id_path": path,
                "rgb_triplet": [200, 200, 200],
            }
            for uid, name, path in ((1, "root", [1]), (2, "CTX", [1, 2]))
        }


ALLEN = AllenGrid()
ALLEN_RECORD = {
    "name": ALLEN.atlas_name,
    "orientation": ALLEN.orientation,
    "shape": list(ALLEN.shape),
    "resolution_um": list(ALLEN.resolution),
}

coordinates = st.floats(min_value=-500.0, max_value=500.0)
triples = st.lists(st.tuples(coordinates, coordinates, coordinates), min_size=1, max_size=6)
nine = st.lists(coordinates, min_size=9, max_size=9)
lengths = st.floats(min_value=50.0, max_value=600.0)
turns = st.floats(min_value=-179.0, max_value=179.0)
angles = st.floats(min_value=0.0, max_value=10.0)
tilts = st.one_of(st.just(0.0), angles, angles.map(lambda angle: -angle))
slants = st.one_of(st.just(0.0), st.floats(min_value=-0.6, max_value=0.6))
fractions = st.floats(min_value=0.0, max_value=1.0)
image_sizes = st.tuples(st.integers(16, 4000), st.integers(16, 4000))
shapes = st.tuples(st.integers(8, 600), st.integers(8, 600), st.integers(8, 600))
voxel_sizes = st.floats(min_value=4.0, max_value=200.0)
affine_parameters = st.fixed_dictionaries(
    {
        "rotation_deg": st.floats(min_value=-35.0, max_value=35.0),
        "scale_x": st.floats(min_value=0.8, max_value=1.25),
        "scale_y": st.floats(min_value=0.8, max_value=1.25),
        "translate_x_mm": st.floats(min_value=-1.0, max_value=1.0),
        "translate_y_mm": st.floats(min_value=-1.0, max_value=1.0),
        "flip": st.booleans(),
        "rotate_quarter": st.sampled_from((0, 90, 180, 270)),
    }
)
stack_affine_parameters = st.lists(affine_parameters, min_size=3, max_size=3)
stack_places = st.lists(
    st.floats(min_value=2.0, max_value=11.0).map(lambda value: round(value, 3)),
    min_size=3,
    max_size=3,
    unique=True,
)
cuts = st.tuples(tilts, tilts)


def quicknii_voxels(points_um: Any, orientation: str, shape: Any, voxel_um: Any) -> np.ndarray:
    """QuickNII's voxels of atlas micrometres, by its own definition: x from
    the left face of the volume, y from the back, z from the bottom, a voxel
    wide per voxel, so a voxel's centre is half a voxel from its faces."""
    from_first_face = np.asarray(points_um, dtype=float) / np.asarray(voxel_um, dtype=float) + 0.5
    columns = []
    for ends, origin_end in zip(QUICKNII_AXES, QUICKNII_ORIGIN_ENDS, strict=True):
        axis = next(index for index, letter in enumerate(orientation) if letter in ends)
        along = from_first_face[:, axis]
        columns.append(along if orientation[axis] == origin_end else shape[axis] - along)
    return np.column_stack(columns)


def at(anchoring: list[float], x: Any, y: Any, size: tuple[int, int]) -> np.ndarray:
    """The atlas point an anchoring gives the image point ``(x, y)``, in
    continuous pixels from the image's top-left corner."""
    values = np.asarray(anchoring)
    across = np.multiply.outer(np.asarray(x, dtype=float) / size[0], values[3:6])
    down = np.multiply.outer(np.asarray(y, dtype=float) / size[1], values[6:])
    return values[:3] + across + down


def plane_map(
    position_mm: float, cut: tuple[float, float], turn: float, size: tuple[int, int], um: float
) -> np.ndarray:
    """A file pixel ``[row, col, 1]`` to atlas micrometres for an image of
    *size* at *um* per pixel, centred on the stand-in's coronal plane at the
    position and cutting angles and turned by *turn* degrees in it."""
    planes = AtlasPlanes.at(ALLEN, "coronal", position_mm, cut[0], cut[1])
    native = planes.pixel_to_index()[:, [1, 0, 2]]
    scale = um / ALLEN.resolution[0]
    cos, sin = scale * math.cos(math.radians(turn)), scale * math.sin(math.radians(turn))
    linear = np.array([[cos, -sin], [sin, cos]])
    centre = np.array([(ALLEN.shape[1] - 1) / 2.0, (ALLEN.shape[2] - 1) / 2.0])
    middle = np.array([(size[1] - 1) / 2.0, (size[0] - 1) / 2.0])
    placed = np.eye(3)
    placed[:2, :2] = linear
    placed[:2, 2] = centre - linear @ middle
    return np.diag(ALLEN.resolution) @ native @ placed


def registration(job: Any) -> dict[str, Any]:
    """The job's public registration, by section, its exports written."""
    job.export("quicknii")
    job.export("registration")
    held = json.loads(Path(job.folder, "registration.json").read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in held["sections"]}


def quint_file(job: Any, name: str) -> dict[str, Any]:
    """An exported QuickNII or VisuAlign file's slices, by section."""
    held = json.loads(Path(job.folder, "exports", name).read_text(encoding="utf-8"))
    return {
        f"{Path(entry['filename']).stem.rsplit('_s', 1)[0]}.png": entry for entry in held["slices"]
    }


def oriented(turned: list[Any]) -> dict[str, dict[str, Any]]:
    """The orientation the affine parameters name, by section, as a host supplies it."""
    return {
        name: {"flip": bool(turn.get("flip")), "rotation_deg": int(turn.get("rotate_quarter", 0))}
        for name, turn in zip(SECTIONS, turned, strict=True)
    }


def place(job: Any, places: list[float], cut: tuple[float, float], turned: list[Any]) -> None:
    """Write every section's position, the cutting angles and the in-plane affine parameters
    (the orientation is the job's, :func:`oriented`)."""
    positioned = job.write(
        [job.section(name).placed_at(mm) for name, mm in zip(SECTIONS, places, strict=True)],
        angles=cut,
    )
    assert positioned.ok, positioned
    moved = job.write(
        [
            adjusted(
                job.section(name),
                shift_mm=(turn.get("translate_x_mm", 0.0), turn.get("translate_y_mm", 0.0)),
                rotate_deg=turn.get("rotation_deg", 0.0),
                scale=(turn.get("scale_x", 1.0), turn.get("scale_y", 1.0)),
                shear=turn.get("shear", 0.0),
                initial_transform="identity",
            )
            for name, turn in zip(SECTIONS, turned, strict=True)
        ]
    )
    assert moved.ok and all(row["status"] == OK for row in moved.rows), moved


def corners(size: Any) -> np.ndarray:
    """The four corner pixels and the middle of an image, as ``[row, col, 1]``."""
    width, height = size
    return np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, width - 1.0, 1.0],
            [height - 1.0, 0.0, 1.0],
            [height - 1.0, width - 1.0, 1.0],
            [(height - 1) // 2, (width - 1) // 2, 1.0],
        ]
    )


@given(st.sampled_from(ORIENTATIONS), shapes, st.tuples(*[voxel_sizes] * 3), triples)
def test_quicknii_voxels_run_from_the_left_back_bottom_corner(
    orientation: str,
    shape: tuple[int, int, int],
    voxel_um: tuple[float, float, float],
    points: list[tuple[float, float, float]],
) -> None:
    """b0ed7477: atlas micrometres become QuickNII voxels by QuickNII's own
    definition whatever the atlas's axes, and the way back is the inverse."""
    atlas = {
        "name": "any",
        "orientation": orientation,
        "shape": list(shape),
        "resolution_um": list(voxel_um),
    }
    given_um = np.asarray(points) * 20.0
    voxels = atlas_um_to_quicknii_points(given_um, atlas)
    assert np.allclose(voxels, quicknii_voxels(given_um, orientation, shape, voxel_um), atol=1e-6)
    assert np.allclose(quicknii_points_to_atlas_um(voxels, atlas), given_um, atol=1e-6)


@given(triples)
def test_the_augmented_atlas_is_the_allen_grid_fourteen_planes_on(
    points: list[tuple[float, float, float]],
) -> None:
    """b0ed7477: a point of the augmented CCFv3 atlas and the Allen point
    fourteen planes nearer the front are one QuickNII voxel, both ways."""
    from langslice.core.atlas.images import AUGMENTED_ATLAS

    allen = {
        "name": "allen_mouse_25um",
        "orientation": "asr",
        "shape": [528, 320, 456],
        "resolution_um": [25.0, 25.0, 25.0],
    }
    augmented = {**allen, "name": AUGMENTED_ATLAS, "shape": [542, 320, 456]}
    on_allen = np.asarray(points) * 20.0
    on_augmented = on_allen + [FRONT_EXTENSION_PLANES * 25.0, 0.0, 0.0]
    voxels = atlas_um_to_quicknii_points(on_augmented, augmented)
    assert np.allclose(voxels, atlas_um_to_quicknii_points(on_allen, allen), atol=1e-6)
    assert np.allclose(voxels, quicknii_voxels(on_allen, "asr", allen["shape"], 25.0), atol=1e-6)
    assert np.allclose(quicknii_points_to_atlas_um(voxels, augmented), on_augmented, atol=1e-6)


@given(
    nine,
    st.sampled_from((10.0, 25.0, 50.0, 100.0)),
    st.sampled_from(("allen_mouse", "kim_unified", "whs_sd_rat")),
)
def test_an_anchoring_changes_grid_by_the_ratio_of_the_voxels(
    numbers: list[float], voxel_um: float, family: str
) -> None:
    """b0ed7477: an Allen atlas of any voxel size is written on QuickNII's
    25 um grid and read back from it; another atlas keeps its own grid."""
    name = f"{family}_{voxel_um:g}um"
    sizes = [voxel_um] * 3
    written = to_target_grid(list(numbers), name, sizes)
    factor = voxel_um / QUICKNII_TARGET_UM if family == "allen_mouse" else 1.0
    assert np.allclose(written, np.asarray(numbers) * factor, atol=1e-6)
    assert np.allclose(from_target_grid(written, name, sizes), numbers, atol=1e-5)


@given(
    st.sampled_from(ORIENTATIONS),
    nine,
    image_sizes,
    st.lists(st.tuples(fractions, fractions), min_size=1, max_size=5),
)
def test_an_anchoring_names_the_atlas_point_of_every_pixel(
    orientation: str,
    numbers: list[float],
    size: tuple[int, int],
    places: list[tuple[float, float]],
) -> None:
    """a4c0b3ce and fec77a33: QuickNII measures an image from its top-left
    corner in fractions of its size and LangSlice from pixel centres; the
    anchoring of a pixel map gives every pixel the atlas point the map gives."""
    atlas = {**ALLEN_RECORD, "orientation": orientation}
    matrix = np.asarray(numbers).reshape(3, 3) * [0.05, 0.05, 20.0]
    width, height = size
    anchoring = anchoring_from_pixel_map(matrix, width, height, atlas)
    rows = np.array([along * (height - 1) for along, _across in places])
    cols = np.array([across * (width - 1) for _along, across in places])
    mapped = (matrix @ np.stack([rows, cols, np.ones_like(rows)])).T
    named = at(anchoring, cols + 0.5, rows + 0.5, size)
    assert np.allclose(named, atlas_um_to_quicknii_points(mapped, atlas), atol=1e-4)
    assert np.allclose(named, quicknii_voxels(mapped, orientation, ALLEN.shape, 100.0), atol=1e-4)


def sheared(numbers: list[float], long: float, short: float, slant: float) -> list[float]:
    """An anchoring whose ``u`` is *long*, whose ``v`` is *short* and leans
    *slant* of its length along ``u``, in the plane two of *numbers* span."""
    origin, first, second = (np.asarray(numbers[start : start + 3]) for start in (0, 3, 6))
    assume(np.linalg.norm(first) > 1.0)
    across = first / np.linalg.norm(first)
    down = second - (second @ across) * across
    assume(np.linalg.norm(down) > 1.0)
    down = down / np.linalg.norm(down)
    return [*origin, *(long * across), *(short * (down + slant * across))]


def miss(exact: list[float], other: list[float]) -> float:
    """The squared distance of two anchorings' axes."""
    return float(np.sum((np.asarray(exact) - np.asarray(other))[3:] ** 2))


@given(nine, lengths, lengths, slants, turns)
def test_the_perpendicular_anchoring_is_the_nearest_one(
    numbers: list[float], long: float, short: float, slant: float, turn: float
) -> None:
    """a4c0b3ce: the anchoring written for a sheared section has
    perpendicular axes, lies in the section's plane about the same centre,
    is as mirrored as the section, and no other such anchoring is nearer;
    an unsheared section's is its own."""
    exact = sheared(numbers, long, short, slant)
    written = perpendicular_anchoring(exact)
    given_values, values = np.asarray(exact), np.asarray(written)
    origin, u, v = given_values[:3], given_values[3:6], given_values[6:]
    new_origin, new_u, new_v = values[:3], values[3:6], values[6:]
    normal = np.cross(u, v) / np.linalg.norm(np.cross(u, v))
    assert abs(new_u @ new_v) < 2e-3
    off_plane = [new_u @ normal, new_v @ normal, (new_origin - origin) @ normal]
    assert np.allclose(off_plane, 0.0, atol=1e-4)
    assert np.allclose(new_origin + (new_u + new_v) / 2.0, origin + (u + v) / 2.0, atol=1e-4)
    assert np.cross(new_u, new_v) @ normal > 0
    if slant == 0.0:
        assert np.allclose(values, given_values, atol=1e-4)
    first = u / np.linalg.norm(u)
    second = np.cross(normal, first)
    angle = math.radians(turn)
    one = math.cos(angle) * first + math.sin(angle) * second
    other = math.cos(angle) * second - math.sin(angle) * first
    rival = [*origin, *((one @ u) * one), *((other @ v) * other)]
    assert miss(exact, written) <= miss(exact, rival) + 1e-3


@given(
    nine,
    lengths,
    lengths,
    slants,
    image_sizes,
    st.lists(st.tuples(*[fractions] * 4), max_size=6),
)
def test_the_markers_carry_the_shear_the_anchoring_drops(
    numbers: list[float],
    long: float,
    short: float,
    slant: float,
    size: tuple[int, int],
    places: list[tuple[float, float, float, float]],
) -> None:
    """a4c0b3ce: with its markers, the perpendicular anchoring shows every
    section point the atlas point the exact, sheared one showed; a section
    without shear or deformation needs no markers."""
    exact = sheared(numbers, long, short, slant)
    written = perpendicular_anchoring(exact)
    width, height = size
    given_markers = [[x * width, y * height, nx * width, ny * height] for x, y, nx, ny in places]
    markers = np.asarray(markers_on_anchoring(given_markers, exact, written, size)).reshape(-1, 4)
    if given_markers:
        before = np.asarray(given_markers)
        assert np.allclose(markers[:, 2:], before[:, 2:])
    else:
        before = np.column_stack([markers[:, 2:], markers[:, 2:]])
        edge_x, edge_y = np.array([0.0, width, 0.0, width]), np.array([0.0, 0.0, height, height])
        apart = np.abs(at(written, edge_x, edge_y, size) - at(exact, edge_x, edge_y, size)).max()
        voxels_per_pixel = max(long / width, short / height)
        assert len(markers) > 0 or apart <= 0.03 * voxels_per_pixel
        assert len(markers) == 0 or slant != 0.0
    shown = at(written, markers[:, 0], markers[:, 1], size)
    assert np.allclose(shown, at(exact, before[:, 0], before[:, 1], size), atol=1e-3)


def placed_job(**kwargs: Any) -> Any:
    """A job of three sections on the stand-in Allen grid."""
    return slab_job(ALLEN, atlas=ALLEN.atlas_name, **kwargs)


@FEW
@given(stack_places, cuts, stack_affine_parameters)
def test_a_registration_read_back_places_every_section_where_it_was(
    places: list[float], cut: tuple[float, float], turned: list[dict[str, Any]]
) -> None:
    """b0ed7477 and 3fe87aa8: quicknii.json, imported into a new job, gives
    every section its position, cutting angles, orientation, six numbers and
    map again, whatever they were."""
    with placed_job(tasks=["position", "transform"], orientation=oriented(turned)) as job:
        place(job, places, cut, turned)
        written = registration(job)
        file = Path(job.folder, "exports", "quicknii.json")
        with placed_job(registration=file, tasks=["nonlinear"]) as again:
            read = registration(again)
        for name in SECTIONS:
            before, after = written[name], read[name]
            pixels = corners(before["image"]["size"]).T
            there = np.asarray(before["pixel_to_atlas_um"]) @ pixels
            assert np.allclose(np.asarray(after["pixel_to_atlas_um"]) @ pixels, there, atol=0.01)
            plane, plane_again = before["parameters"]["plane"], after["parameters"]["plane"]
            moved = abs(plane_again["position_mm"] - plane["position_mm"])
            assert moved <= 1e-5, (file.name, name)
            assert abs(plane_again["pitch_deg"] - plane["pitch_deg"]) < 1e-4
            assert abs(plane_again["yaw_deg"] - plane["yaw_deg"]) < 1e-4
            turn, turn_again = (held["parameters"]["orientation"] for held in (before, after))
            assert (turn_again["rotation_deg"], turn_again["flip"]) == (
                turn["rotation_deg"],
                turn["flip"],
            ), (file.name, name)
            six, six_again = (held["parameters"]["affine"]["params"] for held in (before, after))
            assert np.allclose(six_again, six, atol=1e-5), (file.name, name)


def abba_layout(slices: list[dict[str, Any]]) -> str:
    """*slices* as ABBA's "Export registered slices to QuickNII dataset" writes them
    (``ExportSlicesToQuickNIIDatasetCommand``: a Gson-printed ``QuickNIISeries`` with no
    ``name``, ``target`` or ``aligner``, each slice its ``filename``, ``anchoring``, ``height``
    and ``width`` as doubles and ``nr`` counted from 0, no ``markers``)."""
    rows = [
        {
            "filename": row["filename"],
            "anchoring": row["anchoring"],
            "height": float(row["height"]),
            "width": float(row["width"]),
            "nr": index,
        }
        for index, row in enumerate(slices)
    ]
    return json.dumps({"slices": rows}, indent=2)


def test_a_quicknii_dataset_in_abbas_layout_places_every_section() -> None:
    with placed_job(tasks=["position", "transform"]) as job:
        place(job, [3.0, 6.5, 9.0], (2.5, -1.5), [{}, {"rotation_deg": 10.0}, {}])
        written = registration(job)
        exported = json.loads(Path(job.folder, "exports", "quicknii.json").read_text("utf-8"))
        file = Path(job.folder, "abba_dataset.json")
        file.write_text(abba_layout(exported["slices"]), encoding="utf-8")
        with placed_job(registration=file, tasks=["nonlinear"]) as again:
            read = registration(again)
        for name in SECTIONS:
            pixels = corners(written[name]["image"]["size"]).T
            there = np.asarray(written[name]["pixel_to_atlas_um"]) @ pixels
            assert np.allclose(
                np.asarray(read[name]["pixel_to_atlas_um"]) @ pixels, there, atol=0.01
            )


def test_an_anchoring_read_into_a_job_with_no_pixel_size_keeps_its_in_plane_map() -> None:
    """DeepSlice in a job with no pixel size wrote each section's plane and dropped its
    in-plane transform: the reader gave no six numbers there. Read on the plane
    the file gives, they now place every pixel where the anchoring does."""
    turned = [
        {"rotation_deg": 12.0, "scale_x": 1.15, "scale_y": 0.9, "translate_x_mm": 0.4},
        {"rotation_deg": -20.0, "scale_x": 0.85, "translate_y_mm": -0.3},
        {"scale_y": 1.2, "translate_x_mm": -0.5, "translate_y_mm": 0.2},
    ]
    with placed_job(tasks=["position", "transform"]) as job:
        place(job, [3.0, 6.5, 9.0], (2.5, -1.5), turned)
        written = registration(job)
        file = Path(job.folder, "exports", "quicknii.json")
        with placed_job(tasks=["position", "transform"], pixel_size_um=None) as again:
            read = import_placements(file, opened_behind(again).ctx, width_mapped=True)
            rows = {row.section_id: row for row in read.placements}
            assert {row.pixel_size_source for row in rows.values()} == {"uncalibrated"}
            planes = {name: rows[name].placement.plane for name in SECTIONS}
            made = [
                from_params(again.section(name), tuple(rows[name].placement.params)).at(
                    position_mm=planes[name].position_mm,
                    angles=(planes[name].pitch_deg, planes[name].yaw_deg),
                )
                for name in SECTIONS
            ]
            first = planes[SECTIONS[0]]
            stored = again.write(made, angles=(first.pitch_deg, first.yaw_deg))
            assert stored.ok, stored
            read_back = registration(again)
    for name in SECTIONS:
        pixels = corners(written[name]["image"]["size"]).T
        there = np.asarray(written[name]["pixel_to_atlas_um"]) @ pixels
        here = np.asarray(read_back[name]["pixel_to_atlas_um"]) @ pixels
        assert np.allclose(here, there, atol=ONE_PIXEL_LEVER_UM), name


@FEW
@given(stack_places, cuts, stack_affine_parameters, slants)
def test_the_exported_anchorings_name_the_atlas_points_of_the_maps(
    places: list[float], cut: tuple[float, float], turned: list[dict[str, Any]], slant: float
) -> None:
    """a4c0b3ce and fec77a33: the anchoring written for a section gives its
    corner pixels the atlas points registration.json and the section's maps
    give them; a sheared section's markers carry its shear, and only a
    sheared section has markers."""
    turned = [{**turned[0], "shear": slant}, *turned[1:]]
    with placed_job(tasks=["position", "transform"], orientation=oriented(turned)) as job:
        place(job, places, cut, turned)
        written = registration(job)
        linear, marked = quint_file(job, "quicknii.json"), quint_file(job, "visualign.json")
        for name in SECTIONS:
            size = written[name]["image"]["size"]
            matrix = np.asarray(written[name]["pixel_to_atlas_um"])
            pixels = corners(size)
            mapped = (matrix @ pixels.T).T
            maps = job.section_maps(name, full_resolution=True)
            assert np.allclose(maps.pixel_to_atlas_um, matrix, atol=1e-6)
            drawn = np.asarray(maps.coords, dtype=float)[
                pixels[:, 0].astype(int), pixels[:, 1].astype(int)
            ]
            inside = np.isfinite(drawn).all(axis=1)
            assert inside[-1]
            assert np.allclose(drawn[inside], mapped[inside], atol=0.5)
            entry = marked[name]
            assert linear[name]["anchoring"] == entry["anchoring"]
            assert linear[name]["markers"] == []
            anchoring = list(entry["anchoring"])
            on_target_grid = ALLEN.resolution[0] / QUICKNII_TARGET_UM
            markers = np.asarray(entry["markers"], dtype=float).reshape(-1, 4)
            if len(markers):
                assert name == SECTIONS[0] and slant != 0.0
                section_points = np.column_stack(
                    [markers[:, 3] - 0.5, markers[:, 2] - 0.5, np.ones(len(markers))]
                )
                shown = at(anchoring, markers[:, 0], markers[:, 1], size)
                there = quicknii_voxels((matrix @ section_points.T).T, "asr", ALLEN.shape, 100.0)
                assert np.allclose(shown, there * on_target_grid, atol=1e-3)
            else:
                unsheared = name != SECTIONS[0] or slant == 0.0
                named = at(anchoring, pixels[:, 1] + 0.5, pixels[:, 0] + 0.5, size)
                there = quicknii_voxels(mapped, "asr", ALLEN.shape, 100.0) * on_target_grid
                assert np.allclose(named, there, atol=1e-3 if unsheared else 0.03)


def turned_about(axis: int, degrees: float) -> np.ndarray:
    """The right-handed turn about atlas axis 1 or 2, written out."""
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    if axis == 2:
        return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    return np.array([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]])


@FEW
@given(stack_places, cuts)
def test_a_placed_section_has_the_axes_of_the_plane_cut_at_its_angles(
    places: list[float], cut: tuple[float, float]
) -> None:
    """007acb82 and fec77a33: with no turn and no flip, a pixel down a row of
    a section is one pixel size along the plane's down axis and a pixel
    along a column one along its across axis, both turned by the pitch about
    the across axis and then by the yaw about the down axis, and the middle
    of the section is where its position says, to the tilt's lever."""
    turn = turned_about(1, cut[1]) @ turned_about(2, cut[0])
    with placed_job(tasks=["position", "transform"]) as job:
        place(job, places, cut, [{}, {}, {}])
        written = registration(job)
        for name, position_mm in zip(SECTIONS, places, strict=True):
            held = np.asarray(written[name]["pixel_to_atlas_um"])
            pixel_um = written[name]["image"]["pixel_size_um"]
            wanted = pixel_um * turn[:, 1:]
            assert np.allclose(held[:, :2], wanted, atol=1e-3)
            width, height = written[name]["image"]["size"]
            middle = held @ [(height - 1) / 2.0, (width - 1) / 2.0, 1.0]
            assert abs(middle[0] - position_mm * 1000.0) < ONE_PIXEL_LEVER_UM


def abba_slices(project: str) -> tuple[tuple[float, float], list[tuple[float, np.ndarray]]]:
    """An ABBA project file's slicing rotations and, per slice in its order,
    the slice's location and its affine step (3x4)."""
    with zipfile.ZipFile(project) as held:
        state = json.loads(held.read("state.json").decode("utf-8"))
    slices = []
    for entry in state["slices_state_list"]:
        actions = {action["type"]: action for action in entry["actions"]}
        step = json.loads(actions["RegisterSliceAction"]["registration"]["transform"])
        affine = np.asarray(step["affinetransform3d"], dtype=float).reshape(3, 4)
        slices.append((float(actions["MoveSliceAction"]["location"]), affine))
    return (state["rotationX"], state["rotationY"]), slices


ABBA_ATLAS_POINTS_UM = np.array(
    [[5000.0, 4000.0, 5690.0], [1000.0, 2000.0, 3000.0], [0.0, 0.0, 0.0], [8000.0, 7000.0, 11000.0]]
)
ABBA_WORLD_UNTILTED_MM = np.array(
    [[0.0, 0.0, 5.985], [-2.69, -2.0, 1.985], [-5.69, -4.0, 0.985], [5.31, 3.0, 8.985]]
)


def test_an_abba_world_point_is_the_atlas_point_less_the_centre_and_the_offset() -> None:
    """aa23623c: untilted, ABBA's world is the atlas's (ML, DV, AP) in
    millimetres less the centre (5.69, 4.0), with 0.985 added along the slicing
    axis; the first point is the atlas centre, which has x and y zero."""
    world = atlas_um_to_world(0.0, 0.0)
    placed = ABBA_ATLAS_POINTS_UM @ world[:, :3].T + world[:, 3]
    assert np.allclose(placed, ABBA_WORLD_UNTILTED_MM, atol=1e-9)


@given(st.floats(min_value=-0.15, max_value=0.15), st.floats(min_value=-0.15, max_value=0.15))
def test_an_abba_world_point_tilts_with_the_slicing_rotations(
    rotation_x: float, rotation_y: float
) -> None:
    """aa23623c: tilted by ABBA's slicing rotations, the world z of an atlas
    point is its AP sheared by the tangents of the two rotations and its x and
    y are rescaled by their cosines, about the centre."""
    tan_x, tan_y = math.tan(rotation_x), math.tan(rotation_y)
    cos_x, cos_y = math.cos(rotation_x), math.cos(rotation_y)
    world = atlas_um_to_world(rotation_x, rotation_y)
    placed = ABBA_ATLAS_POINTS_UM @ world[:, :3].T + world[:, 3]
    ml, dv, ap = (ABBA_ATLAS_POINTS_UM[:, axis] / 1000.0 for axis in (2, 1, 0))
    ml, dv = ml - 5.69, dv - 4.0
    assert np.allclose(placed[:, 0], ml / cos_y - tan_x * tan_y * dv, atol=1e-9)
    assert np.allclose(placed[:, 1], dv / cos_x, atol=1e-9)
    assert np.allclose(placed[:, 2], tan_y * ml - tan_x / cos_y * dv + ap + 0.985, atol=1e-9)


def test_the_cutting_angles_are_abbas_slicing_rotations_turned_the_other_way() -> None:
    """aa23623c: a pitch of 5 degrees and a yaw of 3 are ABBA's rotations of
    minus 0.0872665 and minus 0.0523599 radians."""
    assert np.allclose(rotations(5.0, 3.0), [-0.08726646259971647, -0.05235987755982989])


@FEW
@given(stack_places, cuts, stack_affine_parameters)
def test_an_abba_project_places_every_pixel_where_the_maps_do(
    places: list[float], cut: tuple[float, float], turned: list[dict[str, Any]]
) -> None:
    """aa23623c: in an ABBA project every section lies in one slice of
    ABBA's world at the stack's cutting angles, its affine step takes each
    pixel to the world point of the atlas point registration.json gives it,
    and distances on the section stay what they are in the atlas."""
    with placed_job(tasks=["position", "transform"], orientation=oriented(turned)) as job:
        place(job, places, cut, turned)
        written = registration(job)
        order = [row["id"] for row in job.status()["rows"]]
        exported = job.export("abba", warps=False)
        assert exported.sections == order and not exported.skipped
        angles, slices = abba_slices(exported.path)
        assert np.allclose(angles, [-math.radians(cut[0]), -math.radians(cut[1])])
        to_world = atlas_um_to_world(*angles)
        for name, (location, affine) in zip(order, slices, strict=True):
            width, height = written[name]["image"]["size"]
            voxel_mm = written[name]["image"]["pixel_size_um"] / 1000.0
            pixels = corners((width, height))
            atlas_um = (np.asarray(written[name]["pixel_to_atlas_um"]) @ pixels.T).T
            world = atlas_um @ to_world[:, :3].T + to_world[:, 3]
            source = np.column_stack(
                [
                    (pixels[:, 1] - (width - 1) / 2.0) * voxel_mm,
                    (pixels[:, 0] - (height - 1) / 2.0) * voxel_mm,
                    np.zeros(len(pixels)),
                    np.ones(len(pixels)),
                ]
            )
            assert np.allclose(world[:, 2], location, atol=1e-6)
            assert np.allclose((source @ affine.T)[:, :2], world[:, :2], atol=1e-6)
            apart_in_atlas = np.linalg.norm(atlas_um[:, None] - atlas_um[None], axis=-1) / 1000.0
            apart_in_abba = np.linalg.norm(world[:, None, :2] - world[None, :, :2], axis=-1)
            assert np.allclose(apart_in_abba, apart_in_atlas, atol=1e-6)
            frame = section_frame(
                opened_behind(job).job.state,
                opened_behind(job).ctx,
                opened_behind(job).job.state.by_id(name),
            )
            held = abba_placement(frame, *rotations(*cut))
            assert np.allclose(held.native_to_world @ frame.file_to_native(), held.file_to_world)
            assert np.allclose(held.affine_mm[:2, :2], affine[:2, :2])


def heard_by(heard: list[tuple[int, int]]) -> Callable[[int, int], None]:
    """A progress that keeps each ``(done, total)`` it hears in *heard*."""
    return lambda done, total: heard.append((done, total))


def test_the_export_menu_writes_every_format_it_offers() -> None:
    """The window's Export menu writes each of its formats through the
    script's ``job.export``: every one names a file that is there, with
    every placed section in it, and the formats that write their sections one
    by one count them from none to all."""
    from langslice.gui.forms.export import MENU, run_export

    with placed_job(tasks=["position", "transform"]) as job:
        place(job, [4.0, 6.0, 8.0], (0.0, 0.0), [{}, {}, {}])
        for name in sorted(MENU):
            heard: list[tuple[int, int]] = []
            written = run_export(Path(job.folder), name, 100, heard_by(heard))
            assert Path(written.path).exists(), name
            assert written.sections == SECTIONS and not written.skipped, name
            if name in {"qupath", "fiji", "napari", "maps"}:
                assert heard == [(n, 3) for n in range(4)], name


def test_one_format_written_alone_refreshes_the_registration_files_exports() -> None:
    """``registration.json`` lists the QUINT files, so writing them alone
    (the menu's QuickNII, ``job.export("visualign")``) lists them there."""
    from langslice.gui.forms.export import run_export

    with placed_job(tasks=["position", "transform"]) as job:
        place(job, [4.0, 6.0, 8.0], (0.0, 0.0), [{}, {}, {}])
        registration = Path(job.folder) / "registration.json"
        job.export("registration")
        assert json.loads(registration.read_text(encoding="utf-8"))["exports"] == {}
        written = run_export(Path(job.folder), "quicknii", 100, lambda _done, _total: None)
        assert str(registration) in {path for path, _kind in written.files}
        exports = json.loads(registration.read_text(encoding="utf-8"))["exports"]
        assert set(exports) == {"quicknii", "visualign"}


@FEW
@given(stack_places, cuts, stack_affine_parameters)
def test_a_mirrored_section_exports_as_mirrored(
    places: list[float], cut: tuple[float, float], turned: list[dict[str, Any]]
) -> None:
    """ee62c43a and a4c0b3ce: a section mounted flipped is written turned
    over in every export and no other is: a QuickNII image's right, its down
    and the way to the front of the brain make a left hand exactly then, and
    an ABBA affine step turns the image over exactly then."""
    with placed_job(tasks=["position", "transform"], orientation=oriented(turned)) as job:
        place(job, places, cut, turned)
        registration(job)
        order = [row["id"] for row in job.status()["rows"]]
        flipped = {name: bool(turn["flip"]) for name, turn in zip(SECTIONS, turned, strict=True)}
        anchorings = quint_file(job, "quicknii.json")
        _angles, slices = abba_slices(job.export("abba", warps=False).path)
        for name, (_location, affine) in zip(order, slices, strict=True):
            values = np.asarray(anchorings[name]["anchoring"])
            to_the_front = float(np.cross(values[3:6], values[6:])[1])
            assert (to_the_front > 0) is flipped[name]
            assert bool(np.linalg.det(affine[:2, :2]) < 0) is flipped[name]


@settings(max_examples=5, deadline=None, suppress_health_check=list(HealthCheck))
@given(
    affine_parameters,
    cuts,
    st.sampled_from((64, 150, 300)),
    st.floats(min_value=-2.5, max_value=2.5),
    st.floats(min_value=0.3, max_value=0.7),
)
def test_abba_landmark_pairs_lie_on_the_deformation(
    turn: dict[str, Any], cut: tuple[float, float], most: int, push_px: float, where: float
) -> None:
    """0312e9d8 and 5628da1f: every landmark pair of an ABBA warp is a
    section point and the point the deformation takes it to, there are no
    more pairs than asked for, and the spline through them stays near the
    deformation."""
    from langslice.core.geometry.transforms import AffineTransform
    from langslice.job.exports.abba import world_landmarks

    assume(abs(push_px) >= 0.5)
    section = SECTIONS[1]
    with placed_job(orientation=oriented([{}, turn, {}])) as job:
        place(job, [4.0, 6.0, 8.0], cut, [{}, turn, {}])
        fit = job.section(section)
        width, height = fit.fixed_size
        cols, rows = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
        points = np.stack([cols, rows, np.ones_like(cols)], axis=-1)
        native = (points @ np.vstack([fit.fixed_to_moving, [0.0, 0.0, 1.0]]).T)[..., :2]
        away = (cols - where * width) ** 2 + (rows - where * height) ** 2
        native[..., 0] += push_px * np.exp(-away / (2.0 * (width / 6.0) ** 2))
        stored = job.write(
            [job.section(section).deformation_from(native.astype(np.float32), note="bump")]
        )
        assert section in stored.written, stored
        record = opened_behind(job).job.state.by_id(section)
        frame = section_frame(opened_behind(job).job.state, opened_behind(job).ctx, record)
        behind = opened_behind(job).job
        warp = behind.deformations.applied_record(behind.state, record)
        placed = abba_placement(frame, *rotations(*cut))
        marks = world_landmarks(
            frame, warp, placed.file_to_world, placed.native_to_world, max_points=most
        )
        ones = np.ones(len(marks.source_mm))
        on_file = np.column_stack([marks.source_mm, ones]) @ np.linalg.inv(placed.file_to_world).T
        to_native = frame.to_native(warp) @ AffineTransform(frame.grid().affine)
        native = to_native.transform_points(on_file[:, :2])
        taken = np.column_stack([native, ones]) @ placed.native_to_world.T
    assert 4 <= len(marks.source_mm) <= most
    assert np.allclose(taken[:, :2], marks.target_mm, atol=1e-6)
    moved_mm = np.abs(marks.target_mm - marks.source_mm).max()
    assert moved_mm <= abs(push_px) * ALLEN.resolution[0] / 1000.0 + 0.01
    assert moved_mm >= 0.2 * abs(push_px) * ALLEN.resolution[0] / 1000.0
    assert marks.accuracy.atlas.median_mm <= 0.01


@SOME
@given(
    st.floats(min_value=3.0, max_value=10.0),
    st.tuples(st.floats(-8.0, 8.0), st.floats(-8.0, 8.0)),
    st.floats(min_value=-20.0, max_value=20.0),
    st.tuples(st.integers(120, 3000), st.integers(120, 3000)),
    st.floats(min_value=4.0, max_value=9.0),
)
def test_a_dmc_brainmap_placement_reads_back_as_the_map(
    position_mm: float,
    cut: tuple[float, float],
    turn: float,
    size: tuple[int, int],
    width_mm: float,
) -> None:
    """4da8a79f: DMC-BrainMap's point pairs are pixels of the section and
    the voxels the map gives them, half a voxel on; its position reads back
    as the plane's centre voxel, its angles as the whole-voxel shifts, and
    the plane it then cuts stays within three voxels of the section's."""
    matrix = plane_map(position_mm, cut, turn, size, width_mm * 1000.0 / size[0])
    frame = dmc_frame(ALLEN.atlas_name, "asr", ALLEN.shape, ALLEN.resolution, "coronal")
    try:
        placed = dmc_placement(matrix, size, frame)
    except ValueError:
        assume(False)
        return
    on_plane, on_image = np.asarray(placed.atlas_dots), np.asarray(placed.sample_dots)
    assert len(on_plane) == len(on_image) >= 5
    cols = (on_image[:, 0] - 0.5) * (size[0] - 1) / (frame.x.size - 1)
    rows = (on_image[:, 1] - 0.5) * (size[1] - 1) / (frame.y.size - 1)
    voxels = (matrix @ np.stack([rows, cols, np.ones_like(rows)])).T / ALLEN.resolution[0]
    assert np.allclose(on_plane, voxels[:, [2, 1]] + 0.5, atol=5e-3)
    voxel_mm = frame.z.resolution_um / 1000.0
    assert round(-placed.z_mm / voxel_mm) + frame.z_bregma == placed.z_voxel
    for angle, shift, edge in (
        (placed.x_angle_deg, placed.x_shift, frame.x.size),
        (placed.y_angle_deg, placed.y_shift, frame.y.size),
    ):
        assert int(math.tan(math.radians(angle)) * (edge / 2)) == shift
    cut_by_dmc = np.trunc(
        dmc_depth(
            placed.z_voxel,
            placed.x_shift,
            placed.y_shift,
            frame,
            (np.floor(on_plane[:, 0]), np.floor(on_plane[:, 1])),
        )
    )
    assert np.abs(cut_by_dmc - voxels[:, 0]).max() <= 3.0


entries = st.floats(min_value=-0.3, max_value=0.3)
grids = st.tuples(st.integers(8, 64), st.integers(8, 64))
spacings = st.floats(min_value=0.2, max_value=40.0)


@SOME
@given(
    st.lists(entries, min_size=4, max_size=4),
    st.tuples(coordinates, coordinates),
    grids,
    spacings,
    st.tuples(coordinates, coordinates),
)
def test_an_itk_affine_reads_back_as_the_pixel_matrix_it_stands_for(
    skew: list[float],
    shift_px: tuple[float, float],
    size: tuple[int, int],
    spacing: float,
    origin: tuple[float, float],
) -> None:
    """c38b63fe: a transform an outside engine wrote in physical units,
    for a grid with any spacing and origin, is one matrix on the grid's
    pixels, from the object and from its file, and moves every pixel there."""
    matrix = np.eye(3)
    matrix[:2, :2] += np.asarray(skew).reshape(2, 2)
    matrix[:2, 2] = np.asarray(shift_px) / 10.0
    start = np.asarray(origin)
    linear = matrix[:2, :2]
    transform = sitk.AffineTransform(2)
    transform.SetMatrix(linear.ravel().tolist())
    transform.SetTranslation((start - linear @ start + spacing * matrix[:2, 2]).tolist())
    with tempfile.TemporaryDirectory() as root:
        file = Path(root, "affine.tfm")
        sitk.WriteTransform(transform, str(file))
        for source in (transform, file):
            read = itk.linear_matrix(source, size, spacing=spacing, origin=origin)
            assert np.allclose(read, matrix, atol=1e-6)
        moved = itk.mapped_points(file, size, spacing=spacing, origin=origin)
    cols, rows = np.meshgrid(np.arange(size[0], dtype=float), np.arange(size[1], dtype=float))
    there = np.stack([cols, rows, np.ones_like(cols)], axis=-1) @ matrix.T
    assert np.allclose(moved, there[..., :2], atol=1e-6)


@SOME
@given(
    grids,
    spacings,
    st.tuples(st.floats(-2.0, 2.0), st.floats(-2.0, 2.0)),
    st.tuples(st.floats(0.3, 0.7), st.floats(0.3, 0.7)),
)
def test_an_itk_displacement_field_and_its_inverse_undo_each_other(
    size: tuple[int, int],
    spacing: float,
    push_px: tuple[float, float],
    where: tuple[float, float],
) -> None:
    """c38b63fe: a displacement field image in physical units moves every
    pixel as the same field in pixels does, and the inverse of a smooth
    field sends each pixel to the point that the field sends back to it."""
    width, height = size
    cols, rows = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    away = (cols - where[0] * width) ** 2 + (rows - where[1] * height) ** 2
    bump = np.exp(-away / (2.0 * (min(size) / 4.0) ** 2))
    field = np.stack([push_px[0] * bump, push_px[1] * bump], axis=-1)
    grid = np.stack([cols, rows], axis=-1)
    moved = itk.mapped_points(field, size)
    assert np.allclose(moved, grid + field)
    with tempfile.TemporaryDirectory() as root:
        file = itk.write_image(Path(root, "field.mha"), field * spacing, spacing=spacing)
        assert np.allclose(itk.mapped_points(file, size, spacing=spacing), moved, atol=1e-6)
    back = itk.inverted(moved).astype(np.float32)
    returned = cv2.remap(
        moved.astype(np.float32), back[..., 0], back[..., 1], cv2.INTER_LINEAR, borderValue=np.nan
    )
    inner = (slice(3, height - 3), slice(3, width - 3))
    assert np.nanmax(np.abs(returned - grid)[inner]) < 0.1


def test_an_abba_project_without_warps_writes_no_warp() -> None:
    with placed_job(tasks=["position", "transform"]) as job:
        place(job, [4.0, 6.0, 8.0], (0.0, 0.0), [{}, {}, {}])
        written = job.export("abba", warps=False)
        assert written.facts["warped"] == []
