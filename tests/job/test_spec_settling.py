"""A job's settings check what they are given once, save it as given, warn of nothing and open
from an old job file; a folder whose section holds a made image (an ``images`` entry with a
recipe, as older LangSlice wrote) opens as it is, the entry and its file kept and read by no
script."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import langslice
from langslice.job.settings.spec import JobSpec
from tests.refusals import refused
from tests.slab_job import POSITIONS, slab_job

MADE = {
    "source": {"made_by": "recipe", "recipe": {"cells": {"nuclei": 1.0}, "cell_kernel_um": 60.0}},
    "file": "sections/s0/images/density.png",
    "digest": "0123456789abcdef",
    "made": "2026-01-01T00:00:00+00:00",
}


def test_a_registration_file_is_not_combined_with_what_it_supplies() -> None:
    with pytest.raises(ValueError, match="cannot be combined with"):
        JobSpec.make(".", registration=True, inputs={"positions": {"a.png": 1.0}})
    assert JobSpec.make(".", registration=True).tasks == ["nonlinear"]


def test_an_old_job_file_opens_without_the_settings_that_are_gone() -> None:
    old = {
        "image_folder": ".",
        "model": "gpt",
        "preprocess": "auto",
        "image_resolution": "medium",
        "position": {"thickness_um": 40, "playbook": True, "notes": "start at the bulb"},
        "transform": {"notes": "left is notched", "hemisphere_cue": "a notch", "angles": True},
        "nonlinear": {"notes": ""},
        "force_view": True,
    }
    saved = JobSpec.from_dict(old).to_dict()
    assert saved["position"]["thickness_um"] == 40
    assert not {"nonlinear", "transform", "force_view", "image_resolution"} & set(saved)
    assert "notes" not in saved["position"]


@pytest.mark.filterwarnings("error")
def test_supplied_inputs_are_checked_once_and_saved_as_given() -> None:
    spec = JobSpec.make(
        ".",
        inputs={
            "positions": {"a.png": 1},
            "transforms": {"a.png": [1, 0, 0, 0, -1, 0]},
            "angles": {"a.png": {"pitch": 2}},
            "orientation": {"a.png": {"rotation_deg": 450}},
            "damaged_regions": {"a.png": [672, "CTX:left"]},
        },
    )
    assert spec.inputs.section_angles()["a.png"].pitch == 2.0
    assert spec.inputs.stack_angles() is None
    saved = spec.to_dict()["inputs"]
    as_saved = {"kind": "interactive", "params": [1.0, 0.0, 0.0, 0.0, -1.0, 0.0]}
    assert saved["transforms"]["a.png"] == as_saved
    older = JobSpec.make(".", inputs={"transforms": {"a.png": {**as_saved, "mirrored": True}}})
    assert older.inputs.transforms == spec.inputs.transforms
    assert saved["orientation"] == {"a.png": {"rotation_deg": 90}}
    assert saved["damaged_regions"] == {"a.png": ["672", "CTX:left"]}
    assert JobSpec.from_dict(spec.to_dict()) == spec
    assert JobSpec.make(".", inputs={"angles": {}}).inputs.angles is None
    for wrong in (
        {"angles": {"pitch": 1, "a.png": {"pitch": 2}}},
        {"angles": {"pitch": True}},
        {"pixel_size_um": -1.0},
        {"transforms": {"a.png": [1, 2]}},
        {"orientation": {"a.png": {"rotation_deg": 45}}},
        {"damaged_regions": {"a.png": ["CTX:up"]}},
        {"bogus": 1},
    ):
        with pytest.raises(ValueError, match="inputs"):
            JobSpec.make(".", inputs=wrong)
    with pytest.raises(ValueError, match="sagittal"):
        JobSpec.make(".", plane="sagittal", inputs={"damaged_regions": {"a.png": ["CTX:left"]}})


def test_a_folder_holding_made_images_opens_and_keeps_them() -> None:
    with slab_job(positions=POSITIONS) as job:
        folder = Path(job.folder)
        job.close()
        Path(folder, MADE["file"]).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((8, 8), 200, dtype=np.uint8)).save(folder / MADE["file"])
        record_file = folder / "sections" / "s0" / "section.json"
        record = json.loads(record_file.read_text(encoding="utf-8"))
        record_file.write_text(json.dumps({**record, "images": {"density": MADE}}), "utf-8")
        with langslice.open_job(folder) as again:
            section = again.section("s0.png")
            assert "density" not in section.image_names
            with refused("density"):
                section.image("density")
            assert again.write([section.placed_at(0.65)]).ok
        kept = json.loads(record_file.read_text(encoding="utf-8"))
        assert kept["images"]["density"] == MADE and (folder / MADE["file"]).is_file()
