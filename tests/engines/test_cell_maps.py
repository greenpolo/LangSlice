"""Cell maps: the cells a host segmented, read in each shape, drawn as section images,
fitted as extra channels and exported with the circularity they carry."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import langslice
from langslice.core.geometry.image import Image as GridImage
from langslice.core.refusal import RefusalCode
from langslice.core.sections.cells import (
    cell_channels,
    cell_density,
    density_plane,
    fitting_channels,
    mask_centroids,
    match_files,
    section_cells,
)
from langslice.engines import emlddmm, stalign
from langslice.verbs.handle import opened_behind
from tests.refusals import refused
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS, fit_affine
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
    with pytest.raises(ValueError, match="unknown key"):
        cell_channels([{"channel": "a", "folder": "x", "colour": "red"}])
    with pytest.raises(ValueError, match="letters, digits"):
        cell_channels([{"channel": "a b", "folder": "x"}])
    with pytest.raises(ValueError, match="matrix"):
        cell_channels([{"channel": "a", "folder": "x", "transform": [[1, 2]]}])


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
    from langslice.core.sections.cells import CellChannel, SectionCells

    xy = np.array([[50.0, 40.0]] * 5 + [[150.0, 120.0]])
    cells = SectionCells(CellChannel("n", folder="x"), "s", (), xy, np.arange(6))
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
        preprocess="none",
        tasks=["transform"],
        inputs={"cells": entries},
    ) as job:
        ws = opened_behind(job).job.workspace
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
        preprocess="none",
        inputs={"cells": entries},
        **settings,
    )


def made_from_cells(job: langslice.JobHandle, name: str = "density") -> None:
    made = job.make_image(name=name, cells={"nuclei": 1}, cell_kernel_um=30.0, view=False)
    assert made["status"] == "ok", made
    assert made["recipe"]["cells"] == {"nuclei": 1.0}
    assert made["recipe"]["cell_kernel_um"] == 30.0
    assert "clahe_clip" not in made["recipe"] or not made["recipe"]["clahe_clip"]


def test_make_image_draws_cell_maps_as_a_named_image(images: Path) -> None:
    with open_with_cells(images, tasks=["transform"]) as job:
        before = job.status()
        made_from_cells(job)
        looked = job.look(mode="section", sections=["s0.png"], images=["density"])
        assert looked["status"] == "ok", looked
        mixed = job.make_image(name="mixed", weights={"density": 1, "gray": 1}, view=False)
        assert mixed["status"] == "ok", mixed
        wrong = job.make_image(name="bad", cells={"TH": 1}, view=False)
        both = job.make_image(name="bad", cells={"nuclei": 1}, weights={"gray": 1}, view=False)
        kernel = job.make_image(name="bad", cell_kernel_um=5000.0, cells={"nuclei": 1}, view=False)
    assert "density" not in json.dumps(before["result"] if "result" in before else before)
    assert wrong["status"] == "error" and "no cell channel 'TH'" in wrong["message"], wrong
    assert both["status"] == "error" and "no image weights" in both["message"], both
    assert kernel["status"] == "error" and "cell_kernel_um" in kernel["message"], kernel


@pytest.mark.slow
def test_stalign_fits_a_cell_image_as_a_further_channel(images: Path) -> None:
    with open_with_cells(images, tasks=["transform", "nonlinear"]) as job:
        fit_affine(job, ["s1.png"])
        made_from_cells(job)
        proposed = stalign([job.section("s1.png")], extra_images=["density"], iterations=20)
        assert not proposed.failed, proposed.failed
        written = job.write(proposed)
        assert written.ok, written
        section = opened_behind(job).job.state.by_id("s1.png")
        assert section is not None
        assert fitting_channels(
            section, opened_behind(job).job.workspace.settings.cell_channels
        ) == ["nuclei"]
        with refused(RefusalCode.BAD_ARGUMENT):
            stalign([job.section("s1.png")], section_image="density", extra_images=["density"])


@pytest.mark.slow
def test_emlddmm_fits_a_cell_image_as_a_further_channel(images: Path) -> None:
    with open_with_cells(images, tasks=["transform", "nonlinear"]) as job:
        fit_affine(job, list(POSITIONS))
        made_from_cells(job)
        proposed = emlddmm(
            [job.section(name) for name in POSITIONS],
            50.0,
            extra_images=["density"],
            iterations=4,
        )
        assert not proposed.failed, proposed.failed
        written = job.write(proposed)
        assert written.ok, written
        channels = opened_behind(job).job.workspace.settings.cell_channels
        for name in POSITIONS:
            section = opened_behind(job).job.state.by_id(name)
            assert section is not None
            assert fitting_channels(section, channels) == ["nuclei"], name


@pytest.mark.slow
def test_export_traces_a_fit_image_back_to_its_cell_channels(images: Path) -> None:
    with open_with_cells(images, tasks=["transform"]) as job:
        made_from_cells(job)
        mixed = job.make_image(name="mixed", weights={"density": 1, "gray": 1}, view=False)
        assert mixed["status"] == "ok", mixed
        fit_affine(job, ["s0.png"])
        fit_affine(job, ["s1.png"], fixed="mixed")
        exported = job.export_maps(sections=["s0.png", "s1.png"])
        assert exported["status"] == "ok", exported
        folder = Path(job.folder)
    assert exported["circular"] == [{"id": "s1.png", "channels": ["nuclei"]}]
    assert "not independent" in exported["circular_note"]
    for name, fitted_on in (("s0", "false"), ("s1", "true")):
        rows = list(csv.DictReader((folder / "sections" / name / "cells_ccf.csv").open()))
        assert len(rows) == CELLS_PER_SECTION
        assert {row["fitted_on"] for row in rows} == {fitted_on}
        assert all(row["channel"] == "nuclei" for row in rows)
        assert sum(1 for row in rows if row["region_id"] != "0") > CELLS_PER_SECTION // 2
