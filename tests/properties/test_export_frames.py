"""What each export format holds of a placement, read as the program that opens it reads it.

A registration leaves LangSlice as QuickNII and VisuAlign anchorings, an ABBA project or a
DMC-BrainMap folder, and comes back as an anchoring (QuickNII's, ABBA's layout of it, or
DeepSlice's). Each test places three sections at drawn positions, cutting angles and in-plane
transforms, writes the export and checks its numbers against the section's maps by the
format's own definition, written out here (:func:`quicknii_voxels`, :func:`abba_world`,
:func:`dmc_depth`) and not taken from the exporter. The jobs stand on :func:`AllenGrid`, which
has the Allen atlas's name and grid and none of its anatomy.
"""

from __future__ import annotations

import json
import math
import operator
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import langslice
from langslice.core.atlas.atlas import BrainAtlas, BrainGlobeFacts, Structure
from langslice.engines.deepslice_fit import Anchored
from tests.slab_job import POSITIONS, moved_placement, slab_job

SECTIONS = list(POSITIONS)
OK = "ok"
FEW = settings(max_examples=8, deadline=None, suppress_health_check=list(HealthCheck))
QUICKNII_TARGET_UM = 25.0
ONE_PIXEL_LEVER_UM = 8.0
QUICKNII_ORIGIN_ENDS = "lpi"
QUICKNII_AXES = ("lr", "ap", "si")
ABBA_CENTRE_MM = (5.69, 4.0)
ABBA_AP_OFFSET_MM = 0.985
DMC_PAIR_TOLERANCE_VOXELS = 5e-3
DMC_DEPTH_TOLERANCE_VOXELS = 3.0
ORIENTATION = frozenset({"flip", "rotation_deg"})


def AllenGrid() -> BrainAtlas:
    """A stand-in for BrainGlobe's Allen mouse atlas at 100 um: its name,
    orientation, shape and voxel size, around one block of one region."""
    annotation = np.zeros((132, 80, 114), dtype=np.int32)
    annotation[4:-4, 6:-6, 8:-8] = 2
    template = np.where(annotation > 0, 100.0, 0.0).astype(np.float32)
    structures = [
        Structure(id=uid, acronym=name, name=name, structure_id_path=path, rgb_triplet=[200] * 3)
        for uid, name, path in ((1, "root", [1]), (2, "CTX", [1, 2]))
    ]
    facts = BrainGlobeFacts(
        atlas_name="allen_mouse_100um",
        orientation="asr",
        resolution=(100.0, 100.0, 100.0),
        shape=(132, 80, 114),
        structures=tuple(structures),
    )
    return BrainAtlas.from_arrays(facts, {"template": template, "annotation": annotation})


ALLEN = AllenGrid()
VOXEL_UM = ALLEN.resolution[0]
DMC_BREGMA_VOXEL = ALLEN.shape[0] // 2

angles = st.floats(min_value=0.0, max_value=10.0)
tilts = st.one_of(st.just(0.0), angles, angles.map(operator.neg))
slants = st.one_of(st.just(0.0), st.floats(min_value=-0.6, max_value=0.6))
scales = st.floats(min_value=0.8, max_value=1.25)
shifts = st.floats(min_value=-1.0, max_value=1.0)
affine_parameters = st.fixed_dictionaries(
    {
        "rotate_deg": st.floats(min_value=-35.0, max_value=35.0),
        "scale": st.tuples(scales, scales),
        "shift_mm": st.tuples(shifts, shifts),
        "flip": st.booleans(),
        "rotation_deg": st.sampled_from((0, 90, 180, 270)),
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
    """QuickNII's voxels of atlas micrometres, by its own definition: from the left, back,
    bottom corner of the volume, voxel centres at the halves."""
    from_first_face = np.asarray(points_um, dtype=float) / np.asarray(voxel_um, dtype=float) + 0.5
    columns = []
    for ends, origin_end in zip(QUICKNII_AXES, QUICKNII_ORIGIN_ENDS, strict=True):
        axis = next(index for index, letter in enumerate(orientation) if letter in ends)
        along = from_first_face[:, axis]
        columns.append(along if orientation[axis] == origin_end else shape[axis] - along)
    return np.column_stack(columns)


def abba_world(atlas_um: np.ndarray, rotation_x: float, rotation_y: float) -> np.ndarray:
    """ABBA's world millimetres of BrainGlobe ``asr`` micrometres, by its own definition: the
    CCFv3 centre across and down at the origin, the slicing rotations leaning the axes."""
    ap, dv, ml = (np.asarray(atlas_um, dtype=float)[:, axis] / 1000.0 for axis in range(3))
    ml, dv = ml - ABBA_CENTRE_MM[0], dv - ABBA_CENTRE_MM[1]
    tan_x, tan_y = math.tan(rotation_x), math.tan(rotation_y)
    cos_x, cos_y = math.cos(rotation_x), math.cos(rotation_y)
    return np.column_stack(
        [
            ml / cos_y - tan_x * tan_y * dv,
            dv / cos_x,
            tan_y * ml - tan_x / cos_y * dv + ap + ABBA_AP_OFFSET_MM,
        ]
    )


def dmc_depth(
    z_voxel: float, shifts: tuple[int, int], size: tuple[int, int], xy: np.ndarray
) -> np.ndarray:
    """DMC-BrainMap's plane depth at atlas-plane pixels *xy*, by its own definition: the plane
    through its centre voxel *z_voxel* leaning by whole-voxel *shifts* over half its *size*."""
    (x_shift, y_shift), (size_x, size_y) = shifts, size
    if x_shift == 0 and y_shift == 0:
        return np.full(len(xy), float(z_voxel))
    right = (float(x_shift), 0.0, size_x - 1 - size_x / 2)
    top = (float(-y_shift), -size_y / 2, 0.0)
    normal_z = right[1] * top[2] - right[2] * top[1]
    normal_y = right[2] * top[0] - right[0] * top[2]
    normal_x = right[0] * top[1] - right[1] * top[0]
    across = -normal_y * (xy[:, 1] - size_y / 2) - normal_x * (xy[:, 0] - size_x / 2)
    return across / normal_z + z_voxel


def at(anchoring: list[float], x: Any, y: Any, size: tuple[int, int]) -> np.ndarray:
    """The atlas point an anchoring gives the image point ``(x, y)``, in continuous pixels from
    the image's top-left corner."""
    values = np.asarray(anchoring)
    across = np.multiply.outer(np.asarray(x, dtype=float) / size[0], values[3:6])
    down = np.multiply.outer(np.asarray(y, dtype=float) / size[1], values[6:])
    return values[:3] + across + down


def corners(size: Any) -> np.ndarray:
    """The four corner pixels and the middle of an image, as ``[row, col, 1]``."""
    width, height = size
    rows = [0.0, 0.0, height - 1.0, height - 1.0, (height - 1) // 2]
    cols = [0.0, width - 1.0, 0.0, width - 1.0, (width - 1) // 2]
    return np.column_stack([rows, cols, np.ones(5)])


def placed_job(**kwargs: Any) -> Any:
    """A job of three sections on the stand-in Allen grid."""
    kwargs.setdefault("tasks", ["position", "transform"])
    return slab_job(ALLEN, atlas=ALLEN.atlas_name, **kwargs)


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


def oriented(turned: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The orientation the affine parameters name, by section, as a host supplies it."""
    return {
        name: {"flip": turn.get("flip", False), "rotation_deg": turn.get("rotation_deg", 0)}
        for name, turn in zip(SECTIONS, turned, strict=True)
    }


def place(
    job: Any, places: list[float], cut: tuple[float, float], turned: list[dict[str, Any]]
) -> None:
    """Write every section's position, the cutting angles and the in-plane affine parameters
    (:func:`moved_placement`'s; the orientation is the job's, :func:`oriented`)."""
    positioned = job.write(
        [job.section(name).placed_at(mm) for name, mm in zip(SECTIONS, places, strict=True)],
        angles=cut,
    )
    assert positioned.ok, positioned
    moved = job.write(
        [
            job.section(name).transform_from(
                moved_placement(
                    job.section(name),
                    **{key: value for key, value in turn.items() if key not in ORIENTATION},
                )
            )
            for name, turn in zip(SECTIONS, turned, strict=True)
        ]
    )
    assert moved.ok and all(row["status"] == OK for row in moved.rows), moved


def same_places(read: dict[str, Any], written: dict[str, Any], atol_um: float) -> None:
    """Every section of *read* maps its corners and middle where *written* does."""
    for name in SECTIONS:
        pixels = corners(written[name]["size"]).T
        there = np.asarray(written[name]["pixel_to_atlas_um"]) @ pixels
        here = np.asarray(read[name]["pixel_to_atlas_um"]) @ pixels
        assert np.allclose(here, there, atol=atol_um), name


def abba_layout(slices: list[dict[str, Any]]) -> str:
    """*slices* as ABBA's "Export registered slices to QuickNII dataset" writes them
    (``ExportSlicesToQuickNIIDatasetCommand``)."""
    keys = ("filename", "anchoring", "height", "width")
    rows = [{**{key: row[key] for key in keys}, "nr": index} for index, row in enumerate(slices)]
    for row in rows:
        row["height"], row["width"] = float(row["height"]), float(row["width"])
    return json.dumps({"slices": rows}, indent=2)


@FEW
@given(stack_places, cuts, stack_affine_parameters)
def test_a_registration_read_back_in_either_layout_places_every_section_where_it_was(
    places: list[float], cut: tuple[float, float], turned: list[dict[str, Any]]
) -> None:
    with placed_job(orientation=oriented(turned)) as job:
        place(job, places, cut, turned)
        written = registration(job)
        six = {name: job.section(name).fixed_to_moving for name in SECTIONS}
        file = Path(job.folder, "exports", "quicknii.json")
        abba_file = Path(job.folder, "abba_dataset.json")
        abba_file.write_text(abba_layout(json.loads(file.read_text("utf-8"))["slices"]), "utf-8")
        for source in (file, abba_file):
            with placed_job(registration=source, tasks=["nonlinear"]) as again:
                read = registration(again)
                for name in SECTIONS:
                    assert np.allclose(again.section(name).fixed_to_moving, six[name], atol=1e-3)
            same_places(read, written, 0.01)
            for name in SECTIONS:
                plane, plane_again = written[name]["plane"], read[name]["plane"]
                assert abs(plane_again["position_mm"] - plane["position_mm"]) <= 1e-5, name
                assert abs(plane_again["pitch_deg"] - plane["pitch_deg"]) < 1e-4
                assert abs(plane_again["yaw_deg"] - plane["yaw_deg"]) < 1e-4
                turn = (read[name]["rotation_deg"], read[name]["flip"])
                assert turn == (written[name]["rotation_deg"], written[name]["flip"]), name


def test_deepslices_anchorings_place_a_job_with_no_pixel_size_where_they_say(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DeepSlice's answer is read at the job's own width mapping when no pixel size is known."""
    turned = [
        {"rotate_deg": 12.0, "scale": (1.15, 0.9), "shift_mm": (0.4, 0.0)},
        {"rotate_deg": -20.0, "scale": (0.85, 1.0), "shift_mm": (0.0, -0.3)},
        {"scale": (1.0, 1.2), "shift_mm": (-0.5, 0.2)},
    ]
    with placed_job() as job:
        place(job, [3.0, 6.5, 9.0], (2.5, -1.5), turned)
        written = registration(job)
        answers = [
            Anchored(name, int(entry["nr"]), entry["width"], entry["height"], entry["anchoring"])
            for name, entry in quint_file(job, "quicknii.json").items()
        ]
        monkeypatch.setattr(
            "langslice.engines.deepslice_fit._answers", lambda *_args, **_options: answers
        )
        with placed_job(pixel_size_um=None) as again:
            made = langslice.engines.deepslice(again.sections)
            assert not made.failed and again.write(made).ok
            read = registration(again)
    same_places(read, written, ONE_PIXEL_LEVER_UM)
    assert all(read[name]["problem"].startswith("pixel size unknown") for name in SECTIONS)


def abba_slices(project: str) -> tuple[tuple[float, float], list[dict[str, Any]]]:
    """An ABBA project file's slicing rotations and, per slice in its order, its actions by
    type, each registration step by its own type with its transform read from its JSON text."""
    with zipfile.ZipFile(project) as held:
        state = json.loads(held.read("state.json").decode("utf-8"))
    slices = []
    for entry in state["slices_state_list"]:
        actions = {action["type"]: action for action in entry["actions"]}
        for action in entry["actions"]:
            if action["type"] == "RegisterSliceAction":
                step = action["registration"]
                actions[step["type"]] = json.loads(step["transform"])
        slices.append(actions)
    return (state["rotationX"], state["rotationY"]), slices


def abba_affine(actions: dict[str, Any]) -> np.ndarray:
    """A slice's affine step, source millimetres to ABBA's world, as 2x3 of its plane."""
    held = np.asarray(actions["AffineRegistration"]["affinetransform3d"], dtype=float)
    return held.reshape(3, 4)[:2, [0, 1, 3]]


def source_mm(pixels: np.ndarray, size: tuple[int, int], pixel_um: float) -> np.ndarray:
    """File pixels ``[row, col, 1]`` as ABBA's source millimetres about the image centre."""
    width, height = size
    centred = np.column_stack([pixels[:, 1] - (width - 1) / 2.0, pixels[:, 0] - (height - 1) / 2.0])
    return centred * (pixel_um / 1000.0)


def check_anchorings(job: Any, written: dict[str, Any], slant: float) -> None:
    """The QuickNII and VisuAlign files name each section's atlas points by QuickNII's
    definition, VisuAlign's markers carrying the shear an anchoring cannot hold."""
    linear, marked = quint_file(job, "quicknii.json"), quint_file(job, "visualign.json")
    for name in SECTIONS:
        size = written[name]["size"]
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
        on_target_grid = VOXEL_UM / QUICKNII_TARGET_UM
        markers = np.asarray(entry["markers"], dtype=float).reshape(-1, 4)
        if len(markers):
            assert name == SECTIONS[0] and slant != 0.0
            section_points = np.column_stack(
                [markers[:, 3] - 0.5, markers[:, 2] - 0.5, np.ones(len(markers))]
            )
            shown = at(anchoring, markers[:, 0], markers[:, 1], size)
            there = quicknii_voxels((matrix @ section_points.T).T, "asr", ALLEN.shape, VOXEL_UM)
            assert np.allclose(shown, there * on_target_grid, atol=1e-3)
        else:
            unsheared = name != SECTIONS[0] or slant == 0.0
            named = at(anchoring, pixels[:, 1] + 0.5, pixels[:, 0] + 0.5, size)
            there = quicknii_voxels(mapped, "asr", ALLEN.shape, VOXEL_UM) * on_target_grid
            assert np.allclose(named, there, atol=1e-3 if unsheared else 0.03)


def check_abba(
    job: Any, written: dict[str, Any], cut: tuple[float, float], flipped: dict[str, bool]
) -> None:
    """The ABBA project puts each section's pixels at their atlas points in ABBA's world."""
    order = [row["id"] for row in job.status().rows]
    exported = job.export("abba")
    assert exported.sections == order and not exported.skipped
    rotation, slices = abba_slices(exported.path)
    assert np.allclose(rotation, [-math.radians(cut[0]), -math.radians(cut[1])])
    for name, actions in zip(order, slices, strict=True):
        affine = abba_affine(actions)
        pixels = corners(written[name]["size"])
        atlas_um = (np.asarray(written[name]["pixel_to_atlas_um"]) @ pixels.T).T
        world = abba_world(atlas_um, *rotation)
        assert np.allclose(world[:, 2], actions["MoveSliceAction"]["location"], atol=1e-6)
        source = source_mm(pixels, written[name]["size"], written[name]["pixel_size_um"])
        assert np.allclose(source @ affine[:, :2].T + affine[:, 2], world[:, :2], atol=1e-6)
        assert bool(np.linalg.det(affine[:, :2]) < 0) is flipped[name]


def check_dmc(job: Any, written: dict[str, Any]) -> None:
    """DMC-BrainMap's dots pair each section's pixels with their atlas points and its plane
    cuts the section's voxels, by DMC's own depth."""
    exported = job.export("dmc_brainmap")
    folder = Path(exported.path)
    params = json.loads((folder / "params.json").read_text(encoding="utf-8"))
    held = json.loads(
        (folder / "sharpy_track" / "dapi" / "registration.json").read_text(encoding="utf-8")
    )
    frame = params["atlas_info"]["xyz_dict"]
    size = (frame["x"][1], frame["y"][1])
    keys = {Path(file).name.split("_downsampled")[0]: key for key, file in held["imgName"].items()}
    assert exported.sections
    for name in exported.sections:
        key = keys[Path(name).stem]
        on_plane, on_image = np.asarray(held["atlasDots"][key]), np.asarray(held["sampleDots"][key])
        assert len(on_plane) == len(on_image) >= 5
        width, height = written[name]["size"]
        cols = (on_image[:, 0] - 0.5) * (width - 1) / (size[0] - 1)
        rows = (on_image[:, 1] - 0.5) * (height - 1) / (size[1] - 1)
        matrix = np.asarray(written[name]["pixel_to_atlas_um"])
        voxels = (matrix @ np.stack([rows, cols, np.ones_like(rows)])).T / VOXEL_UM
        assert np.allclose(on_plane, voxels[:, [2, 1]] + 0.5, atol=DMC_PAIR_TOLERANCE_VOXELS)
        x_angle, y_angle, z_mm = held["atlasLocation"][key]
        shifts = (
            int(math.tan(math.radians(x_angle)) * (size[0] / 2)),
            int(math.tan(math.radians(y_angle)) * (size[1] / 2)),
        )
        z_voxel = DMC_BREGMA_VOXEL - round(z_mm * 1000.0 / VOXEL_UM)
        cut_by_dmc = np.trunc(dmc_depth(z_voxel, shifts, size, np.floor(on_plane)))
        assert np.abs(cut_by_dmc - voxels[:, 0]).max() <= DMC_DEPTH_TOLERANCE_VOXELS


@FEW
@given(stack_places, cuts, stack_affine_parameters, slants)
def test_every_format_names_the_atlas_points_of_the_maps(
    places: list[float], cut: tuple[float, float], turned: list[dict[str, Any]], slant: float
) -> None:
    turned = [{**turned[0], "shear": slant}, *turned[1:]]
    with placed_job(orientation=oriented(turned)) as job:
        place(job, places, cut, turned)
        written = registration(job)
        check_anchorings(job, written, slant)
        check_abba(
            job,
            written,
            cut,
            {name: turn["flip"] for name, turn in zip(SECTIONS, turned, strict=True)},
        )
        check_dmc(job, written)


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
    """A positive pitch turns about the column axis and a positive yaw about the row axis,
    right-handed, the yaw after the pitch."""
    turn = turned_about(1, cut[1]) @ turned_about(2, cut[0])
    with placed_job() as job:
        place(job, places, cut, [{}, {}, {}])
        written = registration(job)
        for name, position_mm in zip(SECTIONS, places, strict=True):
            held = np.asarray(written[name]["pixel_to_atlas_um"])
            assert np.allclose(held[:, :2], written[name]["pixel_size_um"] * turn[:, 1:], atol=1e-3)
            width, height = written[name]["size"]
            middle = held @ [(height - 1) / 2.0, (width - 1) / 2.0, 1.0]
            assert abs(middle[0] - position_mm * 1000.0) < ONE_PIXEL_LEVER_UM


@settings(max_examples=2, deadline=None, suppress_health_check=list(HealthCheck))
@given(affine_parameters, cuts, st.floats(min_value=0.5, max_value=2.5), st.booleans())
def test_an_abba_warps_landmark_pairs_lie_on_the_deformation(
    turn: dict[str, Any], cut: tuple[float, float], push_px: float, back: bool
) -> None:
    name, push_px = SECTIONS[1], -push_px if back else push_px
    with placed_job(orientation=oriented([{}, turn, {}])) as job:
        place(job, [4.0, 6.0, 8.0], cut, [{}, turn, {}])
        section = job.section(name)
        native = section.native_xy(warp="linear").copy()
        bump = [np.sin(np.linspace(0, np.pi, n)) for n in native.shape[:2]]
        native[..., 0] += push_px * np.outer(*bump)
        assert job.write([section.deformation_from(native.astype(np.float32))]).ok
        rotation, slices = abba_slices(job.export("abba").path)
        actions = slices[[row["id"] for row in job.status().rows].index(name)]
        pairs = actions["BigWarpSource2DRegistration"]["realTransform"]
        pairs = pairs["wrappedTransform"]["wrappedTransform"]
        before, after = np.asarray(pairs["tgtPts"]).T, np.asarray(pairs["srcPts"]).T
        affine, warped = abba_affine(actions), job.section(name)
        on_source = np.linalg.solve(affine[:, :2], (before - affine[:, 2]).T).T
        file_xy = on_source / (warped.pixel_size_um / 1000.0) + (np.array(warped.file_size) - 1) / 2
        atlas_um = warped.transform_points(file_xy, src="file", dst="atlas_um")
    inside = np.isfinite(atlas_um).all(axis=1)
    assert inside.sum() >= 4
    assert np.allclose(abba_world(atlas_um[inside], *rotation)[:, :2], after[inside], atol=1e-6)
    moved_mm = np.abs(after - before).max()
    assert 0.2 * abs(push_px) * VOXEL_UM / 1000.0 <= moved_mm
    assert moved_mm <= abs(push_px) * VOXEL_UM / 1000.0 + 0.01


def test_the_export_menu_writes_every_format_it_offers() -> None:
    from langslice.gui.forms.export import MENU, run_export

    with placed_job() as job:
        place(job, [4.0, 6.0, 8.0], (0.0, 0.0), [{}, {}, {}])
        heard: list[tuple[int, ...]] = []
        for name in sorted(MENU):
            heard.clear()
            written = run_export(Path(job.folder), name, lambda *step: heard.append(step))
            assert Path(written.path).exists(), name
            assert written.sections == SECTIONS and not written.skipped, name
            if name == "abba":
                assert written.facts.warped == []
            if name in {"qupath", "fiji", "napari", "maps"}:
                assert heard == [(n, 3) for n in range(4)], name
