"""SPOmiAlign with RoMa's matching stood in for: matches that move tissue further than
``max_match_shift_um`` are dropped, the fill between matches stays within their displacements,
``initial_transform="linear"`` fits again from the linear placement, a section that fails leaves
the others, a matcher that cannot load is refused once, and a script's own pixels fit as the
named images do."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.refusal import RefusedError
from langslice.engines.spomialign_fit import api, engine
from langslice.engines.spomialign_fit.engine import H, W
from tests.slab_job import POSITIONS, place_affine, slab_job

FIRST, SECOND, THIRD = POSITIONS


def matched_to_itself(*_given: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pixel of a coarse grid matched to itself, most confident first."""
    ys, xs = np.mgrid[8:H:32, 8:W:32].astype(np.float64)
    ends = np.stack([xs.ravel(), ys.ravel()], axis=1)
    return ends, ends.copy(), np.linspace(1.0, 0.0, len(ends))


@pytest.fixture
def matcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSLICE_SERVICE", "off")
    monkeypatch.setattr(engine.executor, "kept", lambda key, load: load())
    monkeypatch.setattr(engine, "load_matcher", lambda device: object())
    monkeypatch.setattr(engine, "ranked_matches", matched_to_itself)


def test_a_match_moving_tissue_further_than_the_limit_is_dropped() -> None:
    atlas = np.array([[100.0, 100.0], [200.0, 300.0], [400.0, 500.0], [600.0, 700.0]])
    section = atlas + np.array([[3.0, 4.0], [30.0, 0.0], [0.0, -9.0], [8.0, 6.0]])
    canvas = np.zeros((H, W, 3), np.uint8)
    for limit_px, kept in ((None, [0, 1, 2, 3]), (10.0, [0, 2, 3])):
        pair = engine.EnginePair(
            target=canvas,
            source=canvas,
            keep=np.ones((H, W), bool),
            smoothing_px=15.0,
            max_shift_px=limit_px,
        )
        assert list(engine.choose_pairs(pair, atlas, section, np.eye(3), top_k=10)) == kept


def test_the_warp_between_matches_stays_within_their_displacements() -> None:
    rng = np.random.default_rng(0)
    atlas = np.stack([rng.integers(100, 400, 3000), rng.integers(200, 700, 3000)], axis=1)
    shift = (atlas[:, 0] - 100.0) / 300.0 * 20.0
    section = atlas + np.stack([shift, np.zeros(3000)], axis=1)
    field = engine.smoothed_field(section, atlas.astype(np.float64), 15.0)[..., 0]
    assert -shift.max() - 1e-3 <= field.min() < 0.9 * -shift.max()
    assert field.max() <= -shift.min() + 1e-3


def test_a_warp_from_the_linear_placement_replaces_the_one_held(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []

    def run(mode: str, matches: int, device: str, pair: Any) -> engine.EngineAnswer:
        seen.append(pair)
        residual = np.zeros((*pair.pair.target.shape[:2], 2), np.float32)
        return engine.WarpFit(pairs=matches, matrix=np.eye(3)[:2], residual=residual)

    monkeypatch.setattr(api, "_load", lambda device: None)
    monkeypatch.setattr(api, "_run", run)
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        linear = section.native_xy(warp="linear")
        assert job.write([section.deformation_from(linear + 3.0, digest=section.digest)]).ok
        on_top = engines.spomialign(job.section(FIRST), fit="warp", max_match_shift_um=500.0)
        again = engines.spomialign(
            job.section(FIRST), fit="warp", initial_transform="linear", max_match_shift_um=500.0
        )
        stacked, fresh = seen
        assert stacked.applied is not None and fresh.applied is None
        assert (fresh.pair.max_shift_px or 0) > 0
        assert np.allclose(on_top[0].map, linear + 3.0, atol=0.05)
        assert np.allclose(again[0].map, linear, atol=0.05)
        assert job.write([again[0]]).ok
        assert np.allclose(job.section(FIRST).native_xy(), linear, atol=0.05)
        with pytest.raises(RefusedError, match="identity"):
            engines.spomialign(job.section(FIRST), fit="warp", initial_transform="identity")
        with pytest.raises(RefusedError, match="max_match_shift_um is above 0"):
            engines.spomialign(job.section(FIRST), fit="warp", max_match_shift_um=0)


def test_a_section_that_fails_leaves_the_others_and_own_pixels_fit_as_named(
    matcher: None,
) -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST, SECOND])
        made = engines.spomialign(
            [job.section(name) for name in POSITIONS], fit="warp", device="cpu"
        )
        assert [registration.id for registration in made] == [FIRST, SECOND]
        assert {miss.section for miss in made.failed} == {THIRD}
        for registration in made:
            linear = job.section(registration.id).native_xy(warp="linear")
            assert np.allclose(registration.map, linear, atol=0.05)
        nothing = np.zeros(job.section(SECOND).fixed_size[::-1], bool)
        masked = engines.spomialign(job.section(SECOND), fit="warp", mask=nothing, device="cpu")
        assert not list(masked) and {miss.section for miss in masked.failed} == {SECOND}
        section = job.section(FIRST)
        own = np.asarray(section.image("preprocessed").array)
        volume = np.asarray(job.atlas.volume("nissl"))
        given = engines.spomialign(
            section, fit="warp", section_image=own, atlas_image=volume, device="cpu"
        )
        assert not given.failed and np.array_equal(given[0].map, made[0].map)


def test_a_matcher_that_cannot_load_is_refused_once_for_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loads: list[Any] = []

    def no_weights(device: Any) -> Any:
        loads.append(device)
        raise RuntimeError("no network")

    monkeypatch.setenv("LANGSLICE_SERVICE", "off")
    monkeypatch.setattr(engine.executor, "kept", lambda key, load: load())
    monkeypatch.setattr(engine, "load_matcher", no_weights)
    monkeypatch.setattr(engine, "weights_missing", lambda: ["roma_outdoor.pth"])
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST, SECOND])
        with pytest.raises(RefusedError, match="could not be downloaded"):
            engines.spomialign([job.section(FIRST), job.section(SECOND)], device="cpu")
        assert len(loads) == 1
