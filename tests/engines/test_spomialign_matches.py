"""SPOmiAlign's matching as a step of its own: the matches it would fit, in the section's image
file pixels and atlas micrometres, and a fit of matches from anywhere.

The matcher stands in for RoMa with a fixed set of matches: a turn, a stretch and a bend between
the section and its atlas plane on the matcher's grid, each end on the grid as RoMa's are.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.refusal import RefusalCode
from langslice.engines.spomialign_fit import engine
from langslice.engines.spomialign_fit.matching import H, W
from tests.slab_job import POSITIONS, place_affine, slab_job

FIRST, SECOND, THIRD = POSITIONS


def _bent_matches() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Atlas ends, section ends and certainty of a coarse grid of matches, most confident first."""
    ys, xs = np.mgrid[8:H:24, 8:W:24].astype(np.float64)
    section = np.stack([xs.ravel(), ys.ravel()], axis=1)
    angle = 0.03
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    atlas = (section - [W / 2, H / 2]) @ turn.T * 1.04 + [W / 2 + 9, H / 2 - 5]
    atlas[:, 1] += 3.0 * np.sin(section[:, 0] / 90.0)
    inside = (atlas >= 0).all(axis=1) & (atlas[:, 0] < W) & (atlas[:, 1] < H)
    return atlas[inside], section[inside], np.linspace(1.0, 0.0, int(inside.sum()))


def _same_matches() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every match of the coarse grid onto itself."""
    _, section, certainty = _bent_matches()
    return section.copy(), section, certainty


@pytest.fixture
def matcher(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    held: dict[str, Any] = {"matches": _bent_matches, "loads": 0}

    def load(_device: Any) -> object:
        held["loads"] += 1
        return object()

    monkeypatch.setenv("LANGSLICE_SERVICE", "off")
    monkeypatch.setattr(engine.executor, "kept", lambda key, build: build())
    monkeypatch.setattr(engine, "load_matcher", load)
    monkeypatch.setattr(engine, "ranked_matches", lambda *_given: held["matches"]())
    return held


def test_matches_onto_the_placement_lie_where_the_registration_puts_the_section(
    matcher: dict[str, Any],
) -> None:
    matcher["matches"] = _same_matches
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        section_xy, atlas_um, certainty = engines.spomialign_matches(section, device="cpu")
        assert section_xy.shape == (len(certainty), 2) and atlas_um.shape == (len(certainty), 3)
        assert np.all(np.diff(certainty) <= 0)
        assert np.allclose(
            atlas_um, section.transform_points(section_xy, src="file", dst="atlas_um"), atol=1.0
        )

        bent = section.deformation_from(section.native_xy(warp="linear") + 4.0)
        assert job.write([bent]).ok
        section = job.section(FIRST)
        section_xy, atlas_um, _ = engines.spomialign_matches(section, device="cpu")
        assert np.allclose(
            atlas_um, section.transform_points(section_xy, src="file", dst="atlas_um"), atol=1.0
        )


@pytest.mark.parametrize("fit", ["transform", "warp"])
def test_a_fit_of_the_matches_handed_back_is_the_fit_of_roma_s(
    matcher: dict[str, Any], fit: str
) -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST, SECOND])
        sections = [job.section(FIRST), job.section(SECOND)]
        roma = engines.spomialign(sections, fit=fit, device="cpu")
        own = {
            section.id: engines.spomialign_matches(section, device="cpu") for section in sections
        }
        loads = matcher["loads"]
        handed = engines.spomialign(sections, fit=fit, landmarks=own, device="cpu")
        assert matcher["loads"] == loads
        assert not roma.failed and not handed.failed
        for section, ours, theirs in zip(sections, handed, roma, strict=True):
            assert np.abs(ours.map - theirs.map).max() < 0.05
            assert np.abs(ours.map - section.native_xy()).max() > 2.0
            assert "own matches" in ours.note


def test_matches_handed_back_through_a_held_deformation_fit_the_warp_on_top_of_it(
    matcher: dict[str, Any],
) -> None:
    """Through a deformation the atlas ends come back to within a ten-thousandth of a grid pixel
    (its inverse is solved); OpenCV's TELEA fill of the field between matches turns a change that
    small into a few tenths of a pixel away from them, so the two warps agree to half a pixel."""
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        assert job.write([section.deformation_from(section.native_xy(warp="linear") + 4.0)]).ok
        section = job.section(FIRST)
        roma = engines.spomialign(section, fit="warp", device="cpu")
        own = {FIRST: engines.spomialign_matches(section, device="cpu")}
        handed = engines.spomialign(section, fit="warp", landmarks=own, device="cpu")
        assert np.abs(handed[0].map - roma[0].map).max() < 0.5
        assert np.abs(handed[0].map - section.native_xy()).max() > 2.0


def test_a_section_without_its_own_matches_is_matched_and_a_bad_entry_refused(
    matcher: dict[str, Any],
) -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST, SECOND, THIRD])
        sections = [job.section(name) for name in POSITIONS]
        mine = engines.spomialign_matches(sections[0], device="cpu")
        made = engines.spomialign(
            sections,
            landmarks={FIRST: mine[:2], THIRD: (mine[0], mine[1][:, :2])},
            device="cpu",
        )
        assert [registration.id for registration in made] == [FIRST, SECOND]
        assert "own matches" in made[0].note and "own matches" not in made[1].note
        assert [miss.section for miss in made.failed] == [THIRD]
        assert made.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT
        assert "atlas_um" in str(made.failed[0].refusal)
