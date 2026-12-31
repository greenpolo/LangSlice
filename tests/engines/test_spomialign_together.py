"""SPOmiAlign over several sections: one is matched at a time, the rest of their work overlaps,
and what goes wrong is told once for the call or on the section it belongs to.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.refusal import RefusedError
from langslice.engines.spomialign_fit import api, engine
from langslice.engines.spomialign_fit.matching import H, W
from tests.slab_job import POSITIONS, place_affine, slab_job

FIRST, SECOND, THIRD = POSITIONS


class _Matching:
    """Stands in for RoMa: every pixel of a coarse grid matched to itself. It counts the pairs
    matched at once, and holds each fit until another section's fit runs beside it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.inside = 0
        self.most = 0
        self.beside = threading.Barrier(2)

    def ranked(self, *_given: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The matches of one pair, most confident first."""
        with self.lock:
            self.inside += 1
            self.most = max(self.most, self.inside)
        ys, xs = np.mgrid[8:H:32, 8:W:32].astype(np.float64)
        ends = np.stack([xs.ravel(), ys.ravel()], axis=1)
        with self.lock:
            self.inside -= 1
        return ends, ends.copy(), np.linspace(1.0, 0.0, len(ends))

    def smoothed(self, *_given: Any) -> np.ndarray:
        """No displacement, once two sections' fits have met here."""
        self.beside.wait(timeout=30)
        return np.zeros((H, W, 2))


@pytest.fixture
def matching(monkeypatch: pytest.MonkeyPatch) -> _Matching:
    held = _Matching()
    monkeypatch.setenv("LANGSLICE_SERVICE", "off")
    monkeypatch.setattr(engine.executor, "kept", lambda key, load: load())
    monkeypatch.setattr(engine, "load_matcher", lambda device: object())
    monkeypatch.setattr(engine, "ranked_matches", held.ranked)
    return held


def test_sections_are_matched_one_at_a_time_and_fitted_beside_each_other(
    matching: _Matching, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine, "smoothed_field", matching.smoothed)
    monkeypatch.setattr(api, "fits_on_gpu", lambda device: True)
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST, SECOND])
        sections = [job.section(name) for name in (FIRST, SECOND)]
        made = engines.spomialign(sections, fit="warp", device="cpu")
        assert not made.failed
        assert [registration.id for registration in made] == [FIRST, SECOND]
        assert matching.most == 1
        for section, registration in zip(sections, made, strict=True):
            assert np.allclose(registration.map, section.native_xy(warp="linear"), atol=0.05)


def test_a_section_that_cannot_start_or_fails_leaves_the_others(matching: _Matching) -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST, SECOND])
        made = engines.spomialign(
            [job.section(name) for name in POSITIONS], fit="warp", device="cpu"
        )
        assert [registration.id for registration in made] == [FIRST, SECOND]
        assert {miss.section for miss in made.failed} == {THIRD}
        nothing = np.zeros(job.section(SECOND).fixed_size[::-1], bool)
        masked = engines.spomialign(
            [job.section(FIRST), job.section(SECOND)], fit="warp", mask=nothing, device="cpu"
        )
        assert not list(masked)
        assert {miss.section for miss in masked.failed} == {FIRST, SECOND}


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
    monkeypatch.setattr(api.matching, "weights_missing", lambda: ["roma_outdoor.pth"])
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST, SECOND])
        with pytest.raises(RefusedError, match="could not be downloaded"):
            engines.spomialign([job.section(FIRST), job.section(SECOND)], device="cpu")
        assert len(loads) == 1
