"""A script leaves a layer on a section: it is kept under ``layers/``, ``look`` draws it
by name, ``status`` lists it and ``export_maps`` copies it."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from langslice import Layer
from tests.synthetic_job import POSITIONS, synthetic_job

SECTION = next(iter(POSITIONS))


def test_a_layer_a_script_leaves_is_kept_drawn_listed_and_exported() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        points = Layer.points(np.array([[10.0, 12.0], [30.0, 40.0]]), name="cells")
        ref = job.context.writes.add_layer(SECTION, points)
        assert ref.file.startswith("layers/") and ref.name == "cells"
        looked = job.look(mode="section", sections=[SECTION], layers=["cells"])
        assert looked["status"] == "ok" and looked["layers"][0]["drawn"] is True
        listed = job.status()["rows"][0]["layers"]
        assert [(entry["name"], entry["kind"]) for entry in listed] == [("cells", "points")]
        assert job.export_maps()["status"] == "ok"
        folder = Path(job.folder)
        assert (folder / "layers" / "layers.json").is_file()
        assert (folder / "layers" / "s0_0001_cells.csv").is_file()
        assert (folder / "exports" / "layers" / "s0_0001_cells.csv").is_file()
