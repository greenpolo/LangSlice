"""SPOmiAlign's guards against a runaway warp, and fitting a warp again on chosen sections.

SPOmiAlign rejects no outlier matches: one confident false match across a section throws the warp
there by millimetres. ``max_match_shift_um`` drops the matches that move tissue further than that
from where the fit starts, the fill between matches stays within their values, and
``initial_transform="linear"`` fits a warp again from the linear placement instead of on top of
the one the section holds. ``Proposals.where`` and ``Proposals.sections`` pick the sections to
fit again.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.spomialign_fit import api, engine
from langslice.engines.spomialign_fit.matching import H, W
from tests.slab_job import POSITIONS, place_affine, slab_job

FIRST, SECOND, THIRD = POSITIONS


def _pair(max_shift_px: float | None) -> engine.EnginePair:
    canvas = np.zeros((H, W, 3), np.uint8)
    return engine.EnginePair(
        target=canvas,
        source=canvas,
        keep=np.ones((H, W), bool),
        smoothing_px=15.0,
        max_shift_px=max_shift_px,
    )


def test_a_match_moving_tissue_further_than_the_limit_is_dropped() -> None:
    atlas = np.array([[100.0, 100.0], [200.0, 300.0], [400.0, 500.0], [600.0, 700.0]])
    section = atlas + np.array([[3.0, 4.0], [30.0, 0.0], [0.0, -9.0], [8.0, 6.0]])
    on_canvas = np.eye(3)
    assert list(engine.choose_pairs(_pair(None), atlas, section, on_canvas, top_k=10)) == [
        0,
        1,
        2,
        3,
    ]
    assert list(engine.choose_pairs(_pair(10.0), atlas, section, on_canvas, top_k=10)) == [
        0,
        2,
        3,
    ]


def test_the_warp_between_matches_stays_within_their_displacements() -> None:
    rng = np.random.default_rng(0)
    count = 3000
    atlas = np.stack([rng.integers(100, 400, count), rng.integers(200, 700, count)], axis=1).astype(
        np.float64
    )
    shift = (atlas[:, 0] - 100.0) / 300.0 * 20.0
    section = atlas + np.stack([shift, np.zeros(count)], axis=1)
    field = engine.smoothed_field(section, atlas, 15.0)[..., 0]
    to_atlas = -shift
    assert field.min() >= to_atlas.min() - 1e-3
    assert field.max() <= to_atlas.max() + 1e-3
    assert field.min() < 0.9 * to_atlas.min()


def _answers(
    seen: list[list[Any]],
) -> Any:
    def run(mode: str, matches: int, device: str, pairs: list[Any]) -> list[engine.EngineAnswer]:
        seen.append(pairs)
        return [
            engine.EngineAnswer(
                pairs=matches,
                matrix=np.eye(3)[:2],
                residual=np.zeros((*pair.target.shape[:2], 2), np.float32),
            )
            for pair in pairs
        ]

    return run


def test_a_warp_from_the_linear_placement_replaces_the_one_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[list[Any]] = []
    monkeypatch.setattr(api, "_run", _answers(seen))
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        linear = section.native_xy(warp="linear")
        bent = section.deformation_from(linear + 3.0, digest=section.digest)
        assert job.write([bent]).ok

        on_top = engines.spomialign(job.section(FIRST), fit="warp", max_match_shift_um=500.0)
        again = engines.spomialign(
            job.section(FIRST), fit="warp", initial_transform="linear", max_match_shift_um=500.0
        )

        stacked, fresh = seen[0][0], seen[1][0]
        assert stacked.on_grid and not fresh.on_grid
        assert stacked.max_shift_px is not None and fresh.max_shift_px is not None
        assert fresh.max_shift_px > 0
        assert np.allclose(on_top[0].map, linear + 3.0, atol=0.05)
        assert np.allclose(again[0].map, linear, atol=0.05)
        assert again[0].summary["displacement_mm"]["max"] < 0.01
        assert job.write([again[0]]).ok
        assert np.allclose(job.section(FIRST).native_xy(), linear, atol=0.05)


def test_spomialign_refuses_an_unknown_start_or_limit() -> None:
    with slab_job(positions=POSITIONS) as job:
        with pytest.raises(RefusedError) as start:
            engines.spomialign(job.section(FIRST), fit="warp", initial_transform="identity")
        assert start.value.code == RefusalCode.BAD_ARGUMENT
        assert "identity" in str(start.value)
        with pytest.raises(RefusedError) as limit:
            engines.spomialign(job.section(FIRST), fit="warp", max_match_shift_um=0)
        assert limit.value.code == RefusalCode.BAD_ARGUMENT


def test_where_picks_the_proposals_to_fit_again_and_sections_gives_them() -> None:
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        from langslice.job.proposals import Proposals

        made = Proposals(
            tuple(
                job.section(name).placed_at(position)
                for name, position in ((FIRST, 0.5), (SECOND, 1.2), (THIRD, 1.3), (SECOND, 1.25))
            )
        )
        far = made.where(lambda proposal: (proposal.position_mm or 0.0) > 1.1)
        assert [proposal.id for proposal in far] == [SECOND, THIRD, SECOND]
        assert [section.id for section in far.sections] == [SECOND, THIRD]
        assert [proposal.id for proposal in made.select(exclude=far)] == [FIRST]
        assert made.where(lambda proposal: False).sections == []
