"""A job folder whose sections hold made images (an image's ``images`` entry beside
``preprocessed``, with a recipe for its source) opens as it is: nothing is deleted, no fit or
``look`` reads the image by name, and a saved picture that names it is drawn from its file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import langslice
from langslice.core.sections import images
from langslice.core.sections.images import OneImage
from langslice.core.sections.renders import look_token, render_slice
from langslice.core.stack.images import ImageRef, RecipeSource
from langslice.verbs.handle import opened_behind
from tests.refusals import refused
from tests.slab_job import POSITIONS, slab_job

FIRST = next(iter(POSITIONS))
CELL_RECIPE = {
    "weights": "auto",
    "clahe_clip": 0.0,
    "clahe_tiles": 8,
    "n4": False,
    "contrast": None,
    "gamma": None,
    "invert": False,
    "cells": {"nuclei": 1.0},
    "cell_kernel_um": 60.0,
}


def test_a_folder_holding_made_images_opens_and_reads_them_only_as_files() -> None:
    with slab_job(positions=POSITIONS) as job:
        inner = opened_behind(job).job
        record = inner.state.by_id(FIRST)
        assert record is not None
        plane = images.image_plane(inner.workspace, record, images.PREPROCESSED)
        file = inner.layout.section_dir(FIRST) / "images" / "density.png"
        file.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(255 - plane, mode="L").save(file)
        entry = ImageRef(
            source=RecipeSource(recipe=CELL_RECIPE),
            file=inner.layout.relative(file),
            digest=images.digest_of(255 - plane),
            made="2026-01-01T00:00:00+00:00",
        )
        with inner.writing():
            held = inner.state.by_id(FIRST)
            assert held is not None
            held.images["density"] = entry
            inner.commit()
        folder = job.folder
        job.close()
        with langslice.open_job(folder) as again:
            opened = opened_behind(again).job
            kept = opened.state.by_id(FIRST)
            assert kept is not None and kept.images["density"].digest == entry.digest
            assert (Path(folder) / entry.file).is_file()
            section = again.section(FIRST)
            assert "density" not in section.image_names
            with refused("density"):
                section.image("density")
            assert look_token(kept, OneImage("density")).endswith(entry.digest)
            drawn = render_slice(
                opened.workspace, kept, long_edge=max(plane.shape), look=OneImage("density")
            )
            gray = np.asarray(drawn.convert("L"), dtype=np.int16)
            assert abs(int(gray.mean()) - int(255 - plane.mean())) <= 2
