"""The named engines and ``section.fixed_space`` take a script's own images as ``register`` does:
a fixed image grid array or an ``Image`` for the section, an atlas-grid volume or an ``Image``
for the atlas. The section's own pixels given as arrays fit as the named images do.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.refusal import RefusedError
from langslice.engines.spomialign_fit import engine
from langslice.engines.spomialign_fit.matching import H, W
from tests.slab_job import POSITIONS, place_affine, slab_job

NAMES = list(POSITIONS)
FIRST = NAMES[0]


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


@pytest.fixture
def matcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSLICE_SERVICE", "off")
    monkeypatch.setattr(engine.executor, "kept", lambda key, build: build())
    monkeypatch.setattr(engine, "load_matcher", lambda _device: object())
    monkeypatch.setattr(engine, "ranked_matches", lambda *_given: _bent_matches())


def _own(job: Any) -> tuple[np.ndarray, np.ndarray]:
    own = np.asarray(job.section(FIRST).image("preprocessed").array)
    return own, np.asarray(job.atlas.volume("nissl"))


def test_fixed_space_holds_images_of_your_own_under_their_keys() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        own, volume = _own(job)
        space = section.fixed_space(
            fixed={"mine": own, "named": "preprocessed"},
            moving={"volume": volume, "plane": job.atlas.reslice(section.slice_plane, "nissl")},
        )
        assert np.array_equal(space.fixed["mine"], space.fixed["named"])
        named = section.fixed_space()
        assert np.allclose(space.moving["volume"], named.moving["nissl"], atol=1e-4)
        assert np.allclose(space.moving["plane"], named.moving["nissl"], atol=1e-3)
        with pytest.raises(RefusedError, match="fixed is a list of image names"):
            section.fixed_space(fixed=[own])


def test_spomialign_fits_your_own_pixels_as_the_named_images(matcher: None) -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        own, volume = _own(job)
        named = engines.spomialign(section, fit="warp", device="cpu")
        given = engines.spomialign(
            section, fit="warp", section_image=own, atlas_image=volume, device="cpu"
        )
        assert not given.failed
        assert np.array_equal(given[0].map, named[0].map)
        two = np.stack([own] * 2, axis=-1)
        engines.spomialign(section, section_image=two, device="cpu")
