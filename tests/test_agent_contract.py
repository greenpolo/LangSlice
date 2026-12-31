"""The calls the registering agents' scripts make, made as their scripts make them.

Every name used here is one the agents' scripts reached for (``langslice.open_job``,
``job.sections``, ``job.section``, ``job.atlas`` planes and regions, a section's image, native
map, ``placed_at``, ``transform_from``, ``deformation_from``, ``pieces_deformation``,
``overlay``, ``job.mark_damage``, ``job.write`` and the row keys read off it, a registration's
``summary``, ``save`` and ``Registrations.load``, ``langslice.register`` with a method of the
script's own, ``gpu_turn``, ``look`` and ``status``), and only through ``langslice`` itself. No
engine fits: a fit is a map or a matrix of the test's own. A change that breaks one of these
breaks the agents' scripts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import langslice
from tests.slab_job import POSITIONS, slab_job

FIRST, SECOND, THIRD = POSITIONS
ANGLES = (2.0, -1.0)
SHIFT_PX = 3.0
BEND_PX = 1.5
SHIFT_UM = 50.0
SLAB_UM_PER_PX = 50.0


def bent(section: Any) -> np.ndarray:
    """The section's native map pushed sideways along a sine, as a script's warp."""
    held = section.native_xy(warp="linear")
    held[..., 0] += BEND_PX * np.sin(np.linspace(0.0, np.pi, held.shape[1]))[None, :]
    return held


def shifted(section: Any) -> np.ndarray:
    """The section's fixed image grid to native map moved :data:`SHIFT_PX` to the right."""
    matrix = np.array(section.fixed_to_moving, dtype=np.float64)
    matrix[0, 2] += SHIFT_PX
    return matrix


def transformed(job: Any, name: str) -> None:
    """Write section *name* its own placement moved right, as a script writes a linear fit."""
    section = job.section(name)
    assert job.write([section.transform_from(shifted(section), note="script fit")]).ok


class ShiftRight:
    """A method of a script's own: the initial transform moved :data:`SHIFT_UM` along the atlas
    left-right axis."""

    def register(self, fixed: Any, moving: Any, *, initial_transform: Any = None, **_: Any) -> Any:
        """The initial transform, moved."""
        step = np.eye(4)
        step[2, 3] = SHIFT_UM
        moved = langslice.AffineTransform(step) @ initial_transform
        return langslice.RegistrationResult(moved, "shift_right")


def test_a_script_opens_the_job_and_reads_each_section() -> None:
    with slab_job(positions=POSITIONS) as job:
        assert [section.id for section in job.sections] == list(POSITIONS)
        section = job.section("s1")
        assert section.id == section.name == SECOND
        assert section.position_mm == POSITIONS[SECOND]
        assert section.angles == (0.0, 0.0)
        assert section.affine is None and section.deformation is None
        assert not section.damaged_regions
        image = section.image()
        width, height = section.fixed_size
        assert image.array.shape == (height, width) and image.array.dtype == np.float32
        assert np.allclose(image.spacing, section.spacing_mm)
        assert 0.0 <= float(image.array.min()) < float(image.array.max()) <= 255.0
        linear = section.native_xy(warp="linear")
        assert linear.shape == (height, width, 2)
        corner = np.asarray(section.fixed_to_moving) @ np.array([width - 1.0, height - 1.0, 1.0])
        assert np.allclose(linear[-1, -1], corner)
        with pytest.raises(langslice.RefusedError, match="s0.png"):
            job.section("s")
        folder = job.folder
        with langslice.open_job(folder) as again:
            assert [held.id for held in again.sections] == list(POSITIONS)


def test_the_atlas_gives_planes_at_any_depth_and_angles_and_regions_by_name() -> None:
    with slab_job(positions=POSITIONS) as job:
        atlas = job.atlas
        assert atlas.volume("annotation").shape == atlas.shape
        tilted = atlas.planes(1.0, pitch_deg=ANGLES[0], yaw_deg=ANGLES[1])
        flat = atlas.planes(1.0)
        labels = tilted.sample("annotation")
        assert labels.shape == flat.sample("annotation").shape
        assert not np.array_equal(labels, flat.sample("annotation"))
        held = atlas.planes(sections=list(POSITIONS))
        stacked = held.sample("annotation")
        assert stacked.shape[0] == len(POSITIONS)
        section = job.section(FIRST)
        assert np.array_equal(stacked[0], section.plane.sample("annotation"))
        assert np.array_equal(
            atlas.reslice(section.slice_plane, "annotation").array,
            section.plane.sample("annotation"),
        )
        striatum = atlas.regions(["STR"])
        assert striatum.acronyms == ("STR",)
        assert atlas.regions("striatum").acronyms == ("STR",)
        assert atlas.find("ctx").acronyms == ("CTX", "CTXpl", "CTXsp")
        inside = np.isin(labels, striatum.ids)
        assert inside.any() and not inside.all()
        with pytest.raises(langslice.RefusedError, match="Unknown atlas structures: Nope"):
            atlas.regions(["Nope"])


def test_positions_and_angles_are_written_and_each_row_says_what_was_written() -> None:
    with slab_job(positions=POSITIONS) as job:
        moved = {name: mm + 0.05 for name, mm in POSITIONS.items()}
        written = job.write(
            [job.section(name).placed_at(mm) for name, mm in moved.items()], angles=ANGLES
        )
        assert written.ok and not written.failed()
        assert [row["id"] for row in written.rows] == list(POSITIONS)
        assert all(row["status"] == "ok" for row in written.rows)
        assert [row["position_mm"] for row in written.rows] == pytest.approx(list(moved.values()))
        for section in job.sections:
            assert section.angles == ANGLES
            assert section.position_mm == pytest.approx(moved[section.id])
        far = job.write([job.section(FIRST).placed_at(99.0)])
        row = far.rows[0]
        assert row["status"] == "ok" and row["clamped_from_mm"] == 99.0
        assert row["position_mm"] < 99.0
        assert job.section(FIRST).position_mm == pytest.approx(row["position_mm"])


def test_a_matrix_written_as_a_transform_is_the_sections_placement() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(FIRST)
        matrix = shifted(section)
        registration = section.transform_from(matrix, note="script fit", digest=section.digest)
        assert np.allclose(registration.matrix, matrix)
        assert registration.summary == {}
        written = job.write([registration])
        assert written.rows == [{"id": FIRST, "status": "ok"}]
        placed = job.section(FIRST)
        assert placed.affine is not None
        assert np.allclose(placed.fixed_to_moving, matrix)
        assert np.allclose(placed.native_xy(warp="linear")[0, 0], matrix[:, 2])
        candidate = placed.transform_from(matrix, position_mm=1.2, angles=ANGLES)
        assert job.write([candidate]).ok
        assert job.section(FIRST).position_mm == pytest.approx(1.2)
        assert job.section(FIRST).angles == ANGLES


def test_a_map_written_as_a_deformation_reads_back_with_its_numbers() -> None:
    with slab_job(positions=POSITIONS) as job:
        transformed(job, FIRST)
        section = job.section(FIRST)
        target = bent(section)
        registration = section.deformation_from(target, note="script warp")
        summary = registration.summary
        assert summary["displacement_mm"]["max"] > summary["displacement_mm"]["median"] > 0.0
        assert summary["displacement_mm"]["max"] <= BEND_PX * SLAB_UM_PER_PX / 1000.0 + 1e-6
        assert summary["fold_fraction"] == 0.0
        written = job.write([registration])
        assert [(row["id"], row["status"]) for row in written.rows] == [(FIRST, "ok")]
        warped = job.section(FIRST)
        assert warped.deformation is not None
        assert np.abs(warped.native_xy() - target).max() < 1e-3
        assert np.allclose(warped.native_xy(warp="linear"), section.native_xy(warp="linear"))
        moved = job.write([warped.transform_from(shifted(warped))])
        assert moved.ok and job.section(FIRST).deformation is None


def test_each_piece_of_a_section_moves_by_its_own_map() -> None:
    with slab_job(positions=POSITIONS) as job:
        transformed(job, THIRD)
        section = job.section(THIRD)
        width, height = section.fixed_size
        left = np.zeros((height, width), dtype=bool)
        left[:, : width // 2] = True
        still = np.asarray(section.fixed_to_moving)
        nudged = still.copy()
        nudged[0, 2] += 1.0
        registration = section.pieces_deformation([(left, still), (~left, nudged)], note="pieces")
        moved = registration.map - section.native_xy(warp="linear")
        assert np.abs(moved[:, : width // 4]).max() < 1e-6
        assert np.allclose(moved[:, -width // 4 :, 0], 1.0, atol=1e-6)
        assert registration.summary["fold_fraction"] == 0.0
        assert job.write([registration]).ok
        assert job.section(THIRD).deformation is not None


def test_damage_is_marked_and_cleared_by_region() -> None:
    with slab_job(positions=POSITIONS) as job:
        marked = job.mark_damage(section=THIRD, regions=["CTX"], note="torn")
        assert marked["status"] == "ok" and marked["damaged"] is True
        assert job.section(THIRD).damaged_regions == ("CTX",)
        assert job.section(THIRD).damage_note == "torn"
        assert all(not job.section(name).damaged_regions for name in (FIRST, SECOND))
        assert job.mark_damage(section=THIRD, regions=[], note="")["status"] == "ok"
        assert job.section(THIRD).damaged_regions == ()


def test_a_registration_made_before_its_section_changed_is_refused_on_its_row() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECOND)
        late = section.placed_at(1.2, digest=section.digest)
        assert job.write([section.placed_at(1.1)]).ok
        written = job.write([late, job.section(FIRST).placed_at(0.65)])
        assert not written.ok
        stale, fresh = written.rows
        assert stale["id"] == SECOND and stale["status"] != "ok" and stale["message"]
        assert fresh == {"id": FIRST, "status": "ok", "position_mm": 0.65}
        assert [row["id"] for row in written.failed()] == [SECOND]
        assert job.section(SECOND).position_mm == pytest.approx(1.1)
        with pytest.raises(langslice.RefusedError, match="nothing was written"):
            job.write([object()])


def test_a_method_of_the_scripts_own_registers_through_the_library() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(FIRST)
        before = np.asarray(section.fixed_to_moving)
        made = langslice.register(section, ShiftRight())
        assert len(made) == 1 and not made.failed
        expected = before.copy()
        expected[0, 2] += SHIFT_UM / SLAB_UM_PER_PX
        assert np.allclose(made[0].matrix, expected)
        assert job.write(made).ok
        assert np.allclose(job.section(FIRST).fixed_to_moving, expected)


def test_a_registration_saved_to_a_file_loads_back_and_writes(tmp_path: Path) -> None:
    with slab_job(positions=POSITIONS) as job:
        transformed(job, FIRST)
        section = job.section(FIRST)
        registration = section.deformation_from(bent(section), note="saved warp")
        saved = registration.save(tmp_path / "warp")
        loaded = langslice.Registrations.load(saved, job)
        assert [held.id for held in loaded] == [FIRST]
        assert loaded[0].summary == registration.summary
        assert np.abs(loaded[0].map - registration.map).max() < 0.01
        assert job.write(loaded).ok
        assert job.section(FIRST).deformation is not None


def test_a_script_draws_tiles_and_saves_pictures_and_reads_the_status() -> None:
    with slab_job(positions=POSITIONS) as job:
        transformed(job, FIRST)
        section = job.section(FIRST)
        drawn = section.overlay(resolution=300)
        assert drawn.number is None and drawn.path is None
        candidate = section.placed_at(0.7).picture()
        sheet = job.pictures.sheet([drawn, candidate], labels=["now", "0.7 mm"])
        shown = job.pictures.show(sheet)
        assert len(shown) == 1 and Path(shown[0].path).is_file()
        tiles = [np.full((20, 20), 8 * k, np.uint8) for k in range(30)]
        assert len(job.pictures.sheets(tiles, per_sheet=12)) == 3
        looked = job.look(mode="overlay", sections=[FIRST])
        assert looked["pictures"] and Path(looked.pictures[0].path).is_file()
        rows = job.status()["rows"]
        assert [row["id"] for row in rows] == list(POSITIONS)
        assert [row["position_mm"] for row in rows] == list(POSITIONS.values())


def test_a_script_takes_its_gpu_turn_on_a_torch_device() -> None:
    with langslice.gpu_turn(torch.device("cpu")) as turn:
        assert turn.waited_s == 0.0
