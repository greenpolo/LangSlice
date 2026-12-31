"""A job folder whose section holds a made image (an ``images`` entry with a recipe, as older
LangSlice wrote) opens as it is: the entry and its file are kept, and no script reads it by
name."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

import langslice
from tests.refusals import refused
from tests.slab_job import POSITIONS, slab_job

FIRST = next(iter(POSITIONS))
MADE = {
    "source": {"made_by": "recipe", "recipe": {"cells": {"nuclei": 1.0}, "cell_kernel_um": 60.0}},
    "file": "sections/s0/images/density.png",
    "digest": "0123456789abcdef",
    "made": "2026-01-01T00:00:00+00:00",
}


def test_a_folder_holding_made_images_opens_and_keeps_them() -> None:
    with slab_job(positions=POSITIONS) as job:
        folder = Path(job.folder)
        job.close()
        Path(folder, MADE["file"]).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((8, 8), 200, dtype=np.uint8)).save(folder / MADE["file"])
        record_file = folder / "sections" / "s0" / "section.json"
        record = json.loads(record_file.read_text(encoding="utf-8"))
        record["images"] = {"density": MADE}
        record_file.write_text(json.dumps(record), encoding="utf-8")
        with langslice.open_job(folder) as again:
            section = again.section(FIRST)
            assert "density" not in section.image_names
            with refused("density"):
                section.image("density")
            assert again.write([section.placed_at(0.65)]).ok
        kept = json.loads(record_file.read_text(encoding="utf-8"))
        assert kept["images"]["density"] == MADE and (folder / MADE["file"]).is_file()
