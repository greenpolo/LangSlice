"""Cell maps: the cells a host segmented, read in each shape, drawn as a density on a section's
fixed image grid, fitted on and exported with their atlas regions."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import langslice
from langslice.core.geometry.image import Image as GridImage
from langslice.core.sections.cells import (
    cell_channels,
    cell_density,
    density_plane,
    mask_centroids,
    match_files,
    section_cells,
)
from langslice.job.folder.opening import read_spec
from langslice.verbs.jobs import create
from tests.allen_slab import AllenSlab
from tests.refusals import refused
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS, fit_affine
from tests.vendored import recorded

CELLS_PER_SECTION = 60


def section_size(images: Path, name: str) -> tuple[int, int]:
    with Image.open(images / name) as image:
        return image.size


def cell_points(images: Path, name: str, seed: int) -> np.ndarray:
    """Cells spread over the middle of the section, in the file's pixels."""
    width, height = section_size(images, name)
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [
            rng.uniform(0.3 * width, 0.7 * width, CELLS_PER_SECTION),
            rng.uniform(0.3 * height, 0.7 * height, CELLS_PER_SECTION),
        ]
    )


def write_tables(images: Path) -> Path:
    folder = images.parent / "cells"
    folder.mkdir()
    for seed, name in enumerate(POSITIONS):
        xy = cell_points(images, name, seed)
        stem = Path(name).stem
        pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1]}).to_csv(folder / f"{stem}_nuclei.csv")
    return folder


def test_the_shape_of_inputs_cells_is_checked_where_it_enters() -> None:
    channels = cell_channels(
        [{"channel": "TH", "marker": "TH: dopamine", "folder": "cells", "units": "um"}]
    )
    assert channels[0].words() == "TH (TH: dopamine)"
    with pytest.raises(ValueError, match="one of files, folder or table"):
        cell_channels([{"channel": "TH"}])
    with pytest.raises(ValueError, match="twice"):
        cell_channels([{"channel": "a", "folder": "x"}, {"channel": "a", "folder": "y"}])
    with pytest.raises(ValueError, match="colour: Extra inputs are not permitted"):
        cell_channels([{"channel": "a", "folder": "x", "colour": "red"}])
    with pytest.raises(ValueError, match="letters, digits"):
        cell_channels([{"channel": "a b", "folder": "x"}])
    with pytest.raises(ValueError, match="matrix"):
        cell_channels([{"channel": "a", "folder": "x", "transform": [[1, 2]]}])
    with pytest.raises(ValueError, match="section_column: Extra inputs"):
        cell_channels([{"channel": "a", "folder": "x", "section_column": "slide"}])


def test_cell_files_are_matched_to_sections_by_their_leading_words() -> None:
    sections = ["co1_slice3_dapi.tif", "co1_slice35_dapi.tif", "s0.png"]
    matched = match_files(
        ["co1_slice35_cells.csv.gz", "co1_slice3_cells.csv", "s0.csv", "other.csv"], sections
    )
    assert matched == {
        "co1_slice35_dapi.tif": "co1_slice35_cells.csv.gz",
        "co1_slice3_dapi.tif": "co1_slice3_cells.csv",
        "s0.png": "s0.csv",
    }
    with pytest.raises(ValueError, match="two cell files"):
        match_files(["s0_a.csv", "s0_b.csv"], ["s0.png"])


def test_a_label_mask_gives_one_cell_per_label_at_its_centroid() -> None:
    labels = np.zeros((20, 30), np.uint16)
    labels[2:5, 3:6] = 7
    labels[10:12, 20:24] = 9
    xy, ids = mask_centroids(labels)
    assert ids.tolist() == [7, 9]
    np.testing.assert_allclose(xy, [[4.0, 3.0], [21.5, 10.5]])


def test_a_density_image_is_brightest_where_the_cells_are() -> None:
    from langslice.core.sections.cells import FolderCells, SectionCells

    xy = np.array([[50.0, 40.0]] * 5 + [[150.0, 120.0]])
    cells = SectionCells(FolderCells(channel="n", folder="x"), "s", (), xy, np.arange(6))
    plane = density_plane(cells, (100, 80), 2.0, 1.0, kernel_um=20.0)
    assert plane.shape == (80, 100)
    assert plane[20, 25] == plane.max()
    assert 0 < plane[60, 75] < plane[20, 25]
    assert plane[0, 99] == 0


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


def test_every_file_shape_reads_to_the_same_pixels(images: Path) -> None:
    name = "s1.png"
    xy = cell_points(images, name, 1)
    root = images.parent
    um = xy * PIXEL_SIZE_UM
    pd.DataFrame({"x_centroid": um[:, 0], "y_centroid": um[:, 1]}).to_parquet(
        root / "xenium.parquet"
    )
    mosaic_um = PIXEL_SIZE_UM / 2.0
    centre_um = (xy * 2.0 - 3.0) * mosaic_um
    pd.DataFrame({"center_x": centre_um[:, 0], "center_y": centre_um[:, 1]}).to_csv(
        root / "merscope.csv"
    )
    with (root / "micron_to_mosaic_pixel.csv").open("w", newline="") as handle:
        rows = [[1 / mosaic_um, 0, 3.0], [0, 1 / mosaic_um, 3.0], [0, 0, 1]]
        csv.writer(handle, delimiter=" ").writerows(rows)
    stack = pd.DataFrame(
        {"slice": ["s0", "s1", "s1"], "px_x": [1.0, *xy[:2, 0]], "px_y": [1.0, *xy[:2, 1]]}
    )
    stack.to_csv(root / "stack.csv", index=False)
    width, height = section_size(images, name)
    labels = np.zeros((height * 2, width * 2), np.uint16)
    for index, (x, y) in enumerate(xy[:5]):
        col, row = round(x * 2), round(y * 2)
        labels[row : row + 2, col : col + 2] = index + 1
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
    with langslice.create_job(
        images,
        positions=POSITIONS,
        pixel_size_um=PIXEL_SIZE_UM,
        tasks=["transform"],
        inputs={"cells": entries},
    ) as job:
        folder = Path(job.folder)
    ws = create(
        read_spec(folder), folder=folder, atlas_loader=lambda _name: AllenSlab()
    ).job.workspace
    ids = list(POSITIONS)
    channels = {channel.name: channel for channel in ws.settings.cell_channels}
    xenium = section_cells(ws, channels["xenium"], name, ids)
    merscope = section_cells(ws, channels["merscope"], name, ids)
    stacked = section_cells(ws, channels["stack"], name, ids)
    mask = section_cells(ws, channels["mask"], name, ids)
    assert xenium is not None and merscope is not None and stacked is not None
    assert mask is not None
    np.testing.assert_allclose(xenium.xy_px, xy, atol=1e-6)
    np.testing.assert_allclose(merscope.xy_px, xy, atol=1e-6)
    np.testing.assert_allclose(stacked.xy_px, xy[:2], atol=1e-6)
    np.testing.assert_allclose(mask.xy_px, xy[:5] + 0.25, atol=0.6)


def open_with_cells(images: Path, **settings: object) -> langslice.JobHandle:
    folder = write_tables(images)
    entries = [{"channel": "nuclei", "marker": "DAPI: every nucleus", "folder": str(folder)}]
    return langslice.create_job(
        images,
        positions=POSITIONS,
        pixel_size_um=PIXEL_SIZE_UM,
        inputs={"cells": entries},
        **settings,
    )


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
    assert density.shape == stain.shape
    np.testing.assert_allclose(density.affine, stain.affine)
    assert density.array.dtype == np.float32
    assert 0.0 <= float(density.array.min()) and float(density.array.max()) <= 255.0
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
        exported = job.export_maps(sections=["s0.png", "s1.png"])
        assert exported["status"] == "ok", exported
        folder = Path(job.folder)
    assert "circular" not in exported
    for name in ("s0", "s1"):
        rows = list(csv.DictReader((folder / "sections" / name / "cells_ccf.csv").open()))
        assert len(rows) == CELLS_PER_SECTION
        assert "fitted_on" not in rows[0]
        assert all(row["channel"] == "nuclei" for row in rows)
        assert sum(1 for row in rows if row["region_id"] != "0") > CELLS_PER_SECTION // 2
