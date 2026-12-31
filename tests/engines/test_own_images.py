"""The named engines and ``section.fixed_space`` take a script's own images as ``register`` does:
a fixed image grid array or an ``Image`` for the section, an atlas-grid volume or an ``Image``
for the atlas, a dict of them by section id. The section's own pixels given as arrays fit as the
named images do.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines.spomialign_fit import engine
from tests.engines.test_spomialign_matches import _bent_matches
from tests.slab_job import POSITIONS, place_affine, slab_job

NAMES = list(POSITIONS)
FIRST = NAMES[0]


@pytest.fixture
def matcher(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSLICE_SERVICE", "off")
    monkeypatch.setattr(engine.executor, "kept", lambda key, build: build())
    monkeypatch.setattr(engine, "load_matcher", lambda _device: object())
    monkeypatch.setattr(engine, "ranked_matches", lambda *_given: _bent_matches())


def _own(job: Any) -> tuple[dict[str, np.ndarray], np.ndarray]:
    sections = [job.section(name) for name in NAMES]
    own = {section.id: np.asarray(section.image("preprocessed").array) for section in sections}
    return own, np.asarray(job.atlas.volume("nissl"))


def test_fixed_space_holds_images_of_your_own_under_their_keys() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        own, volume = _own(job)
        space = section.fixed_space(
            fixed={"mine": own[FIRST], "named": "preprocessed"},
            moving={"volume": volume, "plane": job.atlas.reslice(section.slice_plane, "nissl")},
        )
        assert np.array_equal(space.fixed["mine"], space.fixed["named"])
        named = section.fixed_space()
        assert np.allclose(space.moving["volume"], named.moving["nissl"], atol=1e-4)
        assert np.allclose(space.moving["plane"], named.moving["nissl"], atol=1e-3)
        with pytest.raises(RefusedError) as refused:
            section.fixed_space(fixed=[own[FIRST]])
        assert refused.value.code == RefusalCode.BAD_ARGUMENT


def test_spomialign_and_its_score_fit_your_own_pixels_as_the_named_images(matcher: None) -> None:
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
        assert given[0].meta["inputs"]["section_image"] == {"name": "ndarray"}
        assert given[0].meta["inputs"]["atlas_image_resolved"] == "ndarray"
        score = engines.matched_fraction(fixed=own, moving=volume)
        assert score(given[0]) == pytest.approx(engines.matched_fraction()(named[0]))
        two = np.stack([own[FIRST]] * 2, axis=-1)
        refused = engines.spomialign(section, section_image=two, device="cpu")
        assert refused.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT
