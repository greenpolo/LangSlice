"""Cell maps: the cells a host segmented, in each file shape, checked where they enter, drawn as
a density on a section's fixed image grid as STalign rasterizes cells, fitted on, and exported
with their atlas regions."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import langslice
from langslice.core.geometry.image import Image as GridImage
from langslice.core.sections.cells import cell_density, match_files
from tests.refusals import refused
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS, fit_affine, place_affine
from tests.vendored import recorded

CELLS_PER_SECTION = 60


def cell_points(images: Path, name: str, seed: int) -> np.ndarray:
    """Cells spread over the middle of the section, in the file's pixels."""
    with Image.open(images / name) as image:
        width, height = image.size
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0.3 * width, 0.7 * width, CELLS_PER_SECTION)
    return np.column_stack([xs, rng.uniform(0.3 * height, 0.7 * height, CELLS_PER_SECTION)])


def open_with_cells(images: Path, entries: list[Any] | None = None, **settings: Any) -> Any:
    """A job on *images* with *entries* as its cells, or a folder of nuclei for every section."""
    if entries is None:
        folder = images.parent / "cells"
        folder.mkdir()
        for seed, name in enumerate(POSITIONS):
            xy = cell_points(images, name, seed)
            pd.DataFrame(xy, columns=["x", "y"]).to_csv(folder / f"{Path(name).stem}_nuclei.csv")
        entries = [{"channel": "nuclei", "marker": "DAPI: every nucleus", "folder": str(folder)}]
    return langslice.create_job(
        images,
        positions=POSITIONS,
        pixel_size_um=PIXEL_SIZE_UM,
        inputs={"cells": entries},
        **settings,
    )


def exported_cells(job: Any, name: str) -> list[dict[str, str]]:
    job.export_maps(sections=[name])
    path = Path(job.folder) / "sections" / Path(name).stem / "cells_ccf.csv"
    return list(csv.DictReader(path.open(encoding="utf-8")))


@pytest.mark.parametrize(
    ("entries", "words"),
    [
        ([{"channel": "TH"}], "one of files, folder or table"),
        ([{"channel": "a", "folder": "x"}, {"channel": "a", "folder": "y"}], "twice"),
        ([{"channel": "a b", "folder": "x"}], "letters, digits"),
        ([{"channel": "a", "folder": "x", "transform": [[1, 2]]}], "matrix"),
    ],
)
def test_the_cells_a_job_is_given_are_checked_where_they_enter(
    images: Path, entries: list[Any], words: str
) -> None:
    with pytest.raises(ValueError, match=words):
        open_with_cells(images, entries)


def test_cell_files_match_sections_by_their_leading_words() -> None:
    sections = ["co1_slice3_dapi.tif", "co1_slice35_dapi.tif", "s0.png"]
    files = ["co1_slice35_cells.csv.gz", "co1_slice3_cells.csv", "s0.csv", "other.csv"]
    assert match_files(files, sections) == {
        sections[0]: files[1],
        sections[1]: files[0],
        sections[2]: files[2],
    }
    with pytest.raises(ValueError, match="two cell files"):
        match_files(["s0_a.csv", "s0_b.csv"], ["s0.png"])


@pytest.mark.parametrize("name", ["stalign_rasterize_30um", "stalign_rasterize_15um"])
def test_a_cell_density_is_stalign_s_rasterized_cells(name: str) -> None:
    """STalign's ``rasterize`` recorded on clustered and scattered cells
    (``tests/vendored.py``), its kernel 2 x blur pixels wide, on its own grid."""
    case = recorded(name)
    step = float(case["dx_um"])
    grid = GridImage.grid(
        case["density"].shape,
        np.array([[step, 0.0, case["cols_um"][0]], [0.0, step, case["rows_um"][0]], [0, 0, 1.0]]),
    )
    points = np.stack([case["x_um"], case["y_um"]], 1)
    ours = cell_density(points, grid, 2.0 * float(case["blur"]) * step)
    assert float(np.abs(ours - case["density"]).max()) < 1e-9
    assert float(ours.sum()) == pytest.approx(len(points))


def test_every_file_shape_exports_the_same_cells(images: Path) -> None:
    name, root = "s1.png", images.parent
    xy = cell_points(images, name, 1)
    mosaic_um = PIXEL_SIZE_UM / 2.0
    xenium = pd.DataFrame(xy * PIXEL_SIZE_UM, columns=["x_centroid", "y_centroid"])
    xenium.to_parquet(root / "xenium.parquet")
    merscope = pd.DataFrame((xy * 2.0 - 3.0) * mosaic_um, columns=["center_x", "center_y"])
    merscope.to_csv(root / "merscope.csv")
    to_mosaic = [[1 / mosaic_um, 0, 3.0], [0, 1 / mosaic_um, 3.0], [0, 0, 1]]
    np.savetxt(root / "micron_to_mosaic_pixel.csv", to_mosaic)
    stack = {"slice": ["s0", "s1", "s1"], "px_x": [1.0, *xy[:2, 0]], "px_y": [1.0, *xy[:2, 1]]}
    pd.DataFrame(stack).to_csv(root / "stack.csv", index=False)
    with Image.open(images / name) as image:
        labels = np.zeros((image.size[1] * 2, image.size[0] * 2), np.uint16)
    for index, (x, y) in enumerate(xy[:5]):
        labels[round(y * 2) : round(y * 2) + 2, round(x * 2) : round(x * 2) + 2] = index + 1
    np.save(root / "mask.npy", labels)
    entries = [
        {"channel": "xenium", "files": {name: "../xenium.parquet"}},
        {
            "channel": "merscope",
            "files": {name: "../merscope.csv"},
            "transform": "../micron_to_mosaic_pixel.csv",
            "pixel_size_um": mosaic_um,
        },
        {"channel": "stack", "table": "../stack.csv", "section_column": "slice"},
        {"channel": "mask", "files": {name: "../mask.npy"}},
    ]
    expected = {"xenium": (xy, 1e-3), "merscope": (xy, 1e-3), "stack": (xy[:2], 1e-3)}
    expected["mask"] = (xy[:5] + 0.25, 0.6)
    with open_with_cells(images, entries, tasks=["transform"]) as job:
        place_affine(job, [name])
        rows = exported_cells(job, name)
    for channel, (want, tolerance) in expected.items():
        read = [row for row in rows if row["channel"] == channel]
        got = np.array([[float(row["x_px"]), float(row["y_px"])] for row in read])
        assert np.allclose(got, want, atol=tolerance), channel
    assert [row["cell"] for row in rows if row["channel"] == "mask"] == ["1", "2", "3", "4", "5"]


def test_a_sections_cell_density_is_a_fixed_image_brightest_where_its_cells_are(
    images: Path,
) -> None:
    with open_with_cells(images, tasks=["transform"]) as job:
        section = job.section("s0.png")
        density = section.cell_density("nuclei", kernel_um=30.0)
        stain = section.image()
        with refused("no cell channel 'TH'"):
            section.cell_density("TH")
        with refused("kernel_um"):
            section.cell_density("nuclei", kernel_um=0.0)
    assert density.shape == stain.shape and density.array.dtype == np.float32
    np.testing.assert_allclose(density.affine, stain.affine)
    assert float(density.array.min()) >= 0.0 and float(density.array.max()) <= 255.0
    height, width = density.shape
    row, col = np.unravel_index(int(np.argmax(density.array)), density.shape)
    assert 0.2 * height < row < 0.8 * height and 0.2 * width < col < 0.8 * width
    assert float(density.array[0, 0]) < 1.0


@pytest.mark.slow
def test_a_fit_takes_a_cell_density_and_the_export_places_every_cell(images: Path) -> None:
    with open_with_cells(images, tasks=["transform"]) as job:
        fit_affine(job, ["s0.png"])
        density = job.section("s1.png").cell_density("nuclei", kernel_um=30.0)
        fit_affine(job, ["s1.png"], fixed=density)
        cells = [exported_cells(job, name) for name in ("s0.png", "s1.png")]
    for rows in cells:
        assert len(rows) == CELLS_PER_SECTION and "fitted_on" not in rows[0]
        assert all(row["channel"] == "nuclei" for row in rows)
        assert sum(1 for row in rows if row["region_id"] != "0") > CELLS_PER_SECTION // 2
