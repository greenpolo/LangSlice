"""What the agents tripped on in the behaviour study, each now taken in stride."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from langslice import engines
from langslice.core.hardware import gpu_turn, on_gpu
from langslice.core.refusal import Refused
from langslice.plugin_api import SectionMask, map_folds
from tests.synthetic_job import POSITIONS, synthetic_job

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
        with pytest.raises(Refused):
            job.section("s")


def test_a_region_is_found_by_its_full_name_in_any_case() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        found = job.atlas.regions("STR")
        by_name = job.atlas.regions(found.names[0].upper())
        assert list(by_name.ids) == list(found.ids)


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
        tissue = 1.0 - SectionMask.outside_tissue(section).excluded
        assert edge.excluded[0].all() and not edge.excluded[edge.shape[0] // 2].all()
        assert not (seen.left_out & edge.left_out).any()
        assert not (seen.left_out & (tissue >= 0.5)).any()


def test_a_script_fits_a_warped_section_from_its_linear_placement() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
        assert job.write(list(engines.stalign(job.section(SECTION), iterations=10))).ok
        assert job.section(SECTION).deformation is not None
        made = engines.elastix(job.section(SECTION))
        assert len(made) == 1 and not made.failed


def test_a_point_read_off_a_picture_lands_on_the_section() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
        section = job.section(SECTION)
        saved = job.pictures.show(section.overlay())[0]
        gridded = saved.gridded(50)
        assert gridded.image.size == saved.image.size and gridded.number == saved.number
        height, width = saved.atlas_um().shape[:2]
        found = saved.to_section([[width / 2, height / 2]], section)
        assert np.isfinite(found).all()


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
