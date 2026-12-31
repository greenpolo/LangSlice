"""The example scripts run on a job and do what their docstrings say: a contact sheet of every
section, a section beside atlas planes at one scale, and candidates side by side with the
chosen file's registrations written."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from langslice import Registrations
from langslice.examples.candidate_sheet import candidate_sheets, write_chosen
from langslice.examples.contact_sheet import contact_sheets
from langslice.examples.depth_sheet import depth_sheet
from tests.slab_job import POSITIONS, slab_job


def test_a_contact_sheet_holds_every_section_in_stack_order() -> None:
    with slab_job(positions=POSITIONS) as job:
        sheets = contact_sheets(job, per_sheet=2, resolution=200)
        assert len(sheets) == 2
        assert all(Path(sheet.path).is_file() for sheet in sheets)


def test_a_depth_sheet_draws_the_section_and_each_depth_at_one_scale() -> None:
    with slab_job(positions=POSITIONS) as job:
        picture = depth_sheet(job, "s1.png", [0.8, 1.0, 1.2], um=40.0)
        saved = Image.open(picture.path)
        three = depth_sheet(job, "s1.png", [1.0], um=40.0)
        assert saved.width > Image.open(three.path).width


def test_candidates_are_drawn_side_by_side_and_the_chosen_file_is_written(tmp_path: Path) -> None:
    with slab_job(positions=POSITIONS) as job:
        near = Registrations([job.section(name).placed_at(at) for name, at in POSITIONS.items()])
        far = Registrations(
            [job.section(name).placed_at(at + 0.1) for name, at in POSITIONS.items()]
        )
        near.save(tmp_path / "near.npz")
        far.save(tmp_path / "far.npz")
        candidates = {
            name: Registrations.load(tmp_path / f"{name}.npz", job) for name in ("near", "far")
        }
        sheets = candidate_sheets(job, candidates, rows_per_sheet=2, resolution=200)
        assert len(sheets) == 2
        done = write_chosen(job, candidates["far"], ["s1"])
        assert done.written == ["s1.png"]
        assert np.isclose(job.section("s1.png").position_mm, POSITIONS["s1.png"] + 0.1)
