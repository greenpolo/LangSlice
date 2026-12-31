"""A warp's flags are measured over the tissue it places and against what it builds on, and an
agent reads them as one line."""

from __future__ import annotations

from typing import Any

import numpy as np

from langslice.core.stack.deformable_record import displacement_report
from langslice.core.stack.deformation import (
    FitSummary,
    FoldsFlag,
    OutsizedFlag,
    RegionFlag,
    Spread,
    flag_words,
)
from tests.job.test_pieces_deformation import _ellipses, _grid, _turned
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTION = "s1.png"


def _codes(registration: Any) -> set[str]:
    record = registration.warp.record
    return {flag.code for flag in record.report.flags}


def test_pieces_moved_on_purpose_are_not_outsized_where_the_same_map_alone_is() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        left, right, centres = _ellipses(height, width)
        to_native = np.vstack([section.fixed_to_moving, [0.0, 0.0, 1.0]])
        moved = to_native @ _turned(5.0, centres[0])
        moved[:2, 2] += [-40.0, 0.0]
        moves = [(left, moved[:2]), (right, (to_native @ _turned(-5.0, centres[1]))[:2])]
        joined = section.pieces_deformation(moves)
        alone = section.deformation_from(np.asarray(joined.map))
        assert "DISPLACEMENT_OUTSIZED" in _codes(alone)
        assert not _codes(joined) & {"DISPLACEMENT_OUTSIZED", "FOLDS"}


def test_an_ordinary_warp_of_a_small_end_section_is_not_outsized() -> None:
    mm_per_px = 0.02
    footprint = np.zeros((300, 300), dtype=bool)
    footprint[30:265, 30:265] = True
    y, x = np.mgrid[0:300, 0:300].astype(np.float64)
    field = np.zeros((300, 300, 2), dtype=np.float32)
    field[..., 0] = 0.5 * np.exp(-((x - 150) ** 2 + (y - 150) ** 2) / (2 * 60.0**2))
    report = displacement_report(field, mm_per_px, footprint)
    assert report.tissue_extent_mm < 5.0 and report.max_mm > 0.1 * 4.7
    assert not report.outsized
    assert report.max_limit_mm == report.median_limit_mm
    field[..., 0] *= 1.4
    assert displacement_report(field, mm_per_px, footprint).outsized


def _folded_in(section: Any, inside: np.ndarray, radius_px: float) -> np.ndarray:
    """The section's linear map, mirrored left to right in a disc deep inside *inside*."""
    from scipy import ndimage

    distance = np.asarray(ndimage.distance_transform_edt(inside), dtype=np.float64)
    row, col = np.unravel_index(int(np.argmax(distance)), inside.shape)
    assert distance[row, col] > 2 * radius_px
    height, width = inside.shape
    grid = np.concatenate([_grid(height, width), np.ones((height, width, 1))], axis=-1)
    disc = (grid[..., 0] - col) ** 2 + (grid[..., 1] - row) ** 2 < radius_px**2
    points = grid.copy()
    points[disc, 0] = 2 * col - points[disc, 0]
    return points @ np.asarray(section.fixed_to_moving).T


def test_a_fold_inside_marked_damage_is_not_flagged_and_one_outside_it_is() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        native = np.asarray(section.native_xy(warp="linear"))
        lost = section.plane.mask(job.atlas.regions("CTX:left"))
        cols = np.clip(np.rint(native[..., 0]).astype(int), 0, lost.shape[1] - 1)
        rows = np.clip(np.rint(native[..., 1]).astype(int), 0, lost.shape[0] - 1)
        folded = _folded_in(section, lost[rows, cols], 5.0)
        unmarked = section.deformation_from(folded)
        assert "FOLDS" in _codes(unmarked)
        assert flag_words(unmarked.warp.numbers).startswith("FOLDS ")
        written = job.write([unmarked])
        assert written.rows[0]["flagged"].startswith("FOLDS ")
        assert set(written.rows[0]) == {"id", "status", "flagged"}
        assert job.mark_damage(section, ["CTX:left"], note="lost")["status"] == "ok"
        marked = job.section(SECTION).deformation_from(folded)
        assert "FOLDS" not in _codes(marked)
        assert marked.warp.record.footprint.sum() < unmarked.warp.record.footprint.sum()


def test_flags_are_one_line_one_entry_per_code() -> None:
    spread = Spread(max=1.234, median=0.2)
    summary = FitSummary(
        displacement_mm=spread,
        fold_fraction=0.004,
        flags=(
            FoldsFlag(fold_fraction=0.004),
            OutsizedFlag(max_mm=1.234, median_mm=0.2, max_limit_mm=1.0, median_limit_mm=1.0),
            RegionFlag(code="REGION_VANISHED", regions=("CA1", "DG", "CA3", "SUB", "VL")),
        ),
    )
    assert flag_words(summary) == (
        "FOLDS 0.4%; DISPLACEMENT_OUTSIZED max 1.23 mm; REGION_VANISHED CA1, DG, CA3 and 2 more"
    )
    assert flag_words(FitSummary(displacement_mm=spread, fold_fraction=0.0)) == ""


def test_flags_are_one_union_read_by_their_code() -> None:
    summary = FitSummary.from_json(
        {
            "displacement_mm": {"max": 0.5, "median": 0.1},
            "fold_fraction": 0.0,
            "flags": [{"code": "REGION_FOLDED", "regions": ["VL"]}],
        }
    )
    assert summary.flags == (RegionFlag(code="REGION_FOLDED", regions=("VL",)),)
    assert flag_words(summary) == "REGION_FOLDED VL"
