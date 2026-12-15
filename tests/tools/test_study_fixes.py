"""What the agents tripped on in the behaviour study, each now taken in stride."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from langslice import engines
from langslice.core.fits.deformable.record import map_folds
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.library.masks import SectionMask
from langslice.runtime.slots import gpu_turn, on_gpu
from tests.deformable_synthetic import STR
from tests.refusals import refused
from tests.registration_calls import elastix
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

SECTION = "s0.png"


def test_numpy_numbers_and_torch_devices_are_taken() -> None:
    assert on_gpu(torch.device("cpu")) is False
    with gpu_turn(torch.device("cpu")) as turn:
        assert turn.waited_s == 0.0
    with synthetic_job(positions=POSITIONS) as job:
        raster = job.section(SECTION).raster(long_edge=np.int64(64))
        assert max(raster.array.shape[:2]) == 64


def test_a_unique_start_of_a_filename_names_its_section() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.section("s1").id == "s1.png"
        with refused(RefusalCode.NOT_FOUND):
            job.section("s")


def test_a_region_is_found_by_its_full_name_in_any_case() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        by_acronym = job.atlas.regions("STR")
        assert list(by_acronym.ids) == [STR]
        for spelled in ("Striatum", "striatum", "STRIATUM", "sTrIaTuM"):
            assert list(job.atlas.regions(spelled).ids) == [STR], spelled
        with pytest.raises(RefusedError) as raised:
            job.atlas.regions("Striatumm")
        assert raised.value.code == RefusalCode.NOT_FOUND


def test_sheets_page_any_number_of_pictures() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        tiles = [np.full((20, 20), i * 8, np.uint8) for i in range(30)]
        pages = job.pictures.sheets(tiles, per_sheet=12)
        assert len(pages) == 3
        assert "page 3 of 3" in pages[-1].caption


def test_a_map_that_turns_over_is_counted() -> None:
    y, x = np.mgrid[0:10, 0:10].astype(np.float64)
    smooth = np.stack([x * 2.0, y], axis=-1)
    assert map_folds(smooth)["fold_fraction"] == 0.0
    folded = smooth.copy()
    folded[:, 5:, 0] = 20.0 - folded[:, 5:, 0]
    assert map_folds(folded)["fold_fraction"] > 0.3


def test_tissue_seen_background_and_unobserved_split_the_section() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        section = job.section(SECTION)
        edge = SectionMask.unobserved(section, edge_um=100.0)
        seen = SectionMask.seen_background(section, edge_um=100.0)
        tissue = SectionMask.tissue(section)
        assert edge.inside[0].all() and not edge.inside[edge.shape[0] // 2].all()
        assert tissue.inside.any() and seen.inside.any()
        assert not (seen.inside & edge.inside).any()
        assert not (seen.inside & tissue.inside).any()
        assert not (tissue.inside & edge.inside & seen.inside).any()
        assert (seen.inside | tissue.inside | edge.inside).all()


@pytest.mark.slow
def test_a_script_fits_a_warped_section_from_its_linear_placement() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        linear = job.section(SECTION).affine
        steps = len(job.section(SECTION).history)
        assert job.write(list(engines.stalign(job.section(SECTION), iterations=10))).ok
        warp = job.section(SECTION).deformation
        assert warp is not None
        assert [step["start"] for step in warp["steps"]] == ["linear"]
        assert "STalign" in warp["steps"][0]["note"]
        assert warp["steps"][0]["settings"]["displacement_um"] > 0
        assert job.section(SECTION).affine == linear
        assert len(job.section(SECTION).history) == steps + 1
        made = elastix(job.section(SECTION))
        assert len(made) == 1 and not made.failed
        assert len(job.section(SECTION).history) == steps + 1
        assert job.section(SECTION).affine == linear


@pytest.mark.slow
def test_a_gridded_picture_is_a_new_picture_whose_file_has_the_grid() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        saved = job.pictures.show(job.section(SECTION).overlay())[0]
        gridded = saved.gridded(50)
        assert gridded.number is None and gridded.path is None
        assert gridded.image.size == saved.image.size
        again = job.pictures.show(gridded)[0]
        assert again.number is not None and again.number != saved.number
        assert again.path != saved.path
        on_disk = np.asarray(Image.open(again.path).convert("RGB")).astype(int)
        plain = np.asarray(Image.open(saved.path).convert("RGB")).astype(int)
        assert np.abs(on_disk - plain).sum() > 0
        assert np.abs(on_disk - np.asarray(gridded.image.convert("RGB")).astype(int)).mean() < 8


@pytest.mark.slow
def test_a_point_read_off_a_picture_lands_on_the_section_it_was_drawn_from() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        saved = job.pictures.show(section.overlay())[0]
        shown = job.pictures.show(saved.gridded(50))[0]
        atlas = shown.atlas_um()
        sought = np.array([[120.0, 90.0], [200.0, 150.0]])
        wanted = section.to_atlas_um(sought, grid="fit")
        pixels = []
        for target in wanted:
            gap = np.linalg.norm(atlas - target.reshape(1, 1, 3), axis=2)
            gap[~np.isfinite(atlas).all(axis=2)] = np.inf
            row, column = np.unravel_index(np.argmin(gap), gap.shape)
            pixels.append([column, row])
        found = shown.to_section(pixels, section)
        assert np.abs(found - sought).max() < 2.0
        caption_band = shown.to_section([[0, atlas.shape[0] - 1]], section)
        assert np.isfinite(caption_band).all() == bool(np.isfinite(atlas[-1, 0]).all())


def test_a_background_script_is_waited_for_in_one_call(tmp_path: Path) -> None:
    with synthetic_job(positions=POSITIONS) as job:
        script = tmp_path / "slow.py"
        script.write_text(
            "import time\nprint('started', flush=True)\ntime.sleep(2)\nraise SystemExit(3)\n"
        )
        folder = str(job.folder)
        command = [sys.executable, "-m", "langslice", "job", folder]
        started = json.loads(
            subprocess.run(
                [*command, "python", "--background", str(script)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        run = started["result"]["run"]
        waited = json.loads(
            subprocess.run(
                [*command, "wait", run, "--timeout", "60"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )
        assert waited["result"]["exit"] == 3
        assert waited["result"]["log_tail"] == ["started"]
