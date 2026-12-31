"""What the agents tripped on in the behaviour study, each taken in stride."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from langslice.core.refusal import RefusedError
from langslice.core.stack.deformable_record import map_folds
from langslice.runtime.slots import gpu_turn, on_gpu
from tests.allen_slab import STR
from tests.refusals import refused
from tests.registration_calls import elastix, fireants
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"


def test_numpy_numbers_and_torch_devices_are_taken() -> None:
    assert on_gpu(torch.device("cpu")) is False
    with gpu_turn(torch.device("cpu")) as turn:
        assert turn.waited_s == 0.0
    with slab_job(positions=POSITIONS) as job:
        raster = job.section(SECTION).raster(long_edge=np.int64(64))
        assert max(raster.array.shape[:2]) == 64


def test_a_unique_start_of_a_filename_names_its_section() -> None:
    with slab_job(positions=POSITIONS) as job:
        assert job.section("s1").id == "s1.png"
        with refused():
            job.section("s")


def test_a_region_is_found_by_its_full_name_in_any_case() -> None:
    with slab_job(positions=POSITIONS) as job:
        by_acronym = job.atlas.regions("STR")
        assert [region.root for region in by_acronym] == [STR]
        for spelled in ("Striatum", "striatum", "STRIATUM", "sTrIaTuM"):
            assert [region.root for region in job.atlas.regions(spelled)] == [STR], spelled
        with pytest.raises(RefusedError, match="Unknown atlas structures: Striatumm"):
            job.atlas.regions("Striatumm")


def test_sheets_page_any_number_of_pictures() -> None:
    with slab_job(positions=POSITIONS) as job:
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


@pytest.mark.slow
def test_a_script_fits_a_warped_section_from_its_linear_placement() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        linear = job.section(SECTION).affine
        assert job.write(list(fireants(job.section(SECTION)))).ok
        warp = job.section(SECTION).deformation
        assert warp is not None
        assert [step["start"] for step in warp.steps] == ["linear"]
        settings = warp.steps[0]["settings"]
        assert settings["engine"] == "FireantsSyNRegistration"
        assert job.section(SECTION).affine == linear
        made = elastix(job.section(SECTION))
        assert len(made) == 1 and not made.failed
        assert job.section(SECTION).deformation == warp
        assert job.section(SECTION).affine == linear
