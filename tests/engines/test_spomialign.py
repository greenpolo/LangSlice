"""SPOmiAlign with RoMa's matching stood in for by every pixel matched to itself: a warp on the
registration or from the linear placement, a section that fails leaving the others, a script's
own pixels fit as the named images do, a matcher that cannot load refused once for the call,
and its arguments checked before any fit."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.engines.spomialign_fit import engine
from langslice.engines.spomialign_fit.engine import H, W
from tests.refusals import refused
from tests.slab_job import POSITIONS, place_affine, slab_job

FIRST, SECOND, THIRD = POSITIONS


def matched_to_itself(*_given: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pixel of a coarse grid matched to itself, most confident first."""
    ys, xs = np.mgrid[8:H:32, 8:W:32].astype(np.float64)
    ends = np.stack([xs.ravel(), ys.ravel()], axis=1)
    return ends, ends.copy(), np.linspace(1.0, 0.0, len(ends))


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> Callable[[Callable[[Any], object]], None]:
    """Stand *load* in for RoMa's loading, with its matching stood in for."""

    def stood(load: Callable[[Any], object]) -> None:
        monkeypatch.setattr(engine.executor, "kept", lambda _key, made: made())
        monkeypatch.setattr(engine, "load_matcher", load)
        monkeypatch.setattr(engine, "ranked_matches", matched_to_itself)

    return stood


def test_a_warp_fits_each_section_alone_from_the_registration_or_the_linear_placement(
    stand_in: Callable[[Callable[[Any], object]], None],
) -> None:
    stand_in(lambda _device: object())
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST, SECOND])
        made = engines.spomialign(job.sections, fit="warp", device="cpu")
        assert [one.id for one in made] == [FIRST, SECOND]
        assert [miss.section for miss in made.failed] == [THIRD]
        for one in made:
            assert np.allclose(one.map, job.section(one.id).native_xy(warp="linear"), atol=0.05)
        nothing = np.zeros(job.section(SECOND).fixed_size[::-1], bool)
        masked = engines.spomialign(job.section(SECOND), fit="warp", mask=nothing, device="cpu")
        assert not list(masked) and [miss.section for miss in masked.failed] == [SECOND]
        given = engines.spomialign(
            job.section(FIRST),
            fit="warp",
            section_image=np.asarray(job.section(FIRST).image("preprocessed").array),
            atlas_image=np.asarray(job.atlas.volume("nissl")),
            device="cpu",
        )
        assert not given.failed and np.array_equal(given[0].map, made[0].map)
        linear = job.section(FIRST).native_xy(warp="linear")
        assert job.write([job.section(FIRST).deformation_from(linear + 3.0)]).ok
        on_top = engines.spomialign(job.section(FIRST), fit="warp", device="cpu")
        again = engines.spomialign(
            job.section(FIRST), fit="warp", initial_transform="linear", device="cpu"
        )
        assert np.allclose(on_top[0].map, linear + 3.0, atol=0.05)
        assert np.allclose(again[0].map, linear, atol=0.05)


def test_a_matcher_that_cannot_load_is_refused_once_for_the_call(
    stand_in: Callable[[Callable[[Any], object]], None], monkeypatch: pytest.MonkeyPatch
) -> None:
    loads: list[object] = []

    def no_weights(device: object) -> object:
        loads.append(device)
        raise RuntimeError("no network")

    stand_in(no_weights)
    monkeypatch.setattr(engine, "weights_missing", lambda: ["roma_outdoor.pth"])
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST, SECOND])
        with refused("could not be downloaded"):
            engines.spomialign([job.section(FIRST), job.section(SECOND)], device="cpu")
        assert len(loads) == 1
        for arguments, words in (
            ({"initial_transform": "identity"}, "identity"),
            ({"max_match_shift_um": 0}, "max_match_shift_um is above 0"),
            ({"fit": "bend"}, "fit is one of"),
        ):
            with refused(words):
                engines.spomialign(job.section(FIRST), **{"fit": "warp", **arguments})
        assert len(loads) == 1
