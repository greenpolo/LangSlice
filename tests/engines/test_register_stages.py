"""``langslice.register``'s stages over a batch: weights name the caller's channels whatever a
preprocessing step adds, a section whose fit fails lands in ``.failed`` while the rest of the
batch goes on, and a bug in a method of the caller's own is raised as it is."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationResult, after_initial
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.refusal import RefusalCode
from langslice.engines.stain import EdgeChannel
from tests.registration_calls import stain
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTIONS = list(POSITIONS)


@dataclass
class Still:
    """A method that records what it is handed and moves nothing."""

    seen: list[dict[str, Any]] = field(default_factory=list)
    answer: Any = None

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        self.seen.append({"fixed": fixed, "moving": moving, **slots})
        if self.answer is not None:
            return RegistrationResult(self.answer, "Still")
        step = AffineTransform.identity(2)
        return RegistrationResult(after_initial(slots["initial_transform"], step), "Still")


def test_weights_name_the_callers_channels_and_the_edge_channel_carries_its_own() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.section(SECTIONS[0])
        still = Still()
        made = engines.register(section, still, preprocess=stain(section), weights=[2.0])
        assert len(made) == 1 and not made.failed, made.failed
        assert tuple(still.seen[0]["weights"]) == (2.0, 1.0)
        assert np.asarray(still.seen[0]["fixed"].array).shape[-1] == 2
        lighter = EdgeChannel(sigma_um=30.0, weight=0.25)
        steps = (*stain(section, edges=False), lighter)
        still = Still()
        engines.register(section, still, preprocess=steps, weights=[2.0])
        assert tuple(still.seen[0]["weights"]) == (2.0, 0.25)


@dataclass
class FailsFirst(Still):
    """A method whose first fit fails as an engine's does, and whose later fits move nothing."""

    failure: Exception = field(default_factory=lambda: RuntimeError("the engine stopped"))

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        if not self.seen:
            self.seen.append({})
            raise self.failure
        return super().register(fixed, moving, **slots)


def test_a_section_whose_fit_fails_fails_alone_and_a_methods_bug_is_raised() -> None:
    with slab_job(positions=POSITIONS) as job:
        sections = [job.section(name) for name in SECTIONS]
        made = engines.register(sections, FailsFirst())
        assert len(made) == len(SECTIONS) - 1
        assert [failed.section for failed in made.failed] == [SECTIONS[0]]
        refusal = made.failed[0].refusal
        assert refusal.code == RefusalCode.FIT_FAILED
        assert "RuntimeError: the engine stopped" in refusal.message
        with pytest.raises(AttributeError):
            engines.register(sections[0], FailsFirst(failure=AttributeError("a typo")))
        wrong = engines.register(sections[0], Still(), moving=np.zeros((5, 7)))
        assert wrong.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT


def test_a_result_that_cannot_become_a_registration_fails_alone() -> None:
    with slab_job(positions=POSITIONS) as job:
        sections = [job.section(name) for name in SECTIONS[:2]]
        made = engines.register(sections, Still(answer=object()))
        assert not made and len(made.failed) == 2
        assert {failed.refusal.code for failed in made.failed} == {RefusalCode.FIT_FAILED}
        assert "did not become a registration" in made.failed[0].refusal.message


def test_a_held_warp_is_refined_through_the_resampling() -> None:
    """``initial_transform="current"`` with ``ResampleToSpacing``: the method starts from an
    affine and sees the atlas read through the held warp, and a method that moves nothing gives
    back the held map."""
    with slab_job(positions=POSITIONS) as job:
        name = SECTIONS[0]
        place_affine(job, [name])
        section = job.section(name)
        linear = section.native_xy(warp="linear")
        rows, cols = linear.shape[:2]
        yy, xx = np.mgrid[0:rows, 0:cols]
        bump = np.exp(-(((yy - rows / 2) / (rows / 6)) ** 2 + ((xx - cols / 2) / (cols / 6)) ** 2))
        bent = linear + bump[..., None] * np.array([4.0, -3.0])
        assert job.write([section.deformation_from(bent)]).ok
        section = job.section(name)
        held = section.native_xy()
        assert not np.allclose(held, linear, atol=0.5)
        still = Still()
        made = engines.register(
            section, still, preprocess=stain(section), initial_transform="current"
        )
        assert len(made) == 1 and not made.failed, made.failed
        assert isinstance(still.seen[0]["initial_transform"], AffineTransform)
        assert np.allclose(made[0].map, held, atol=0.05)


def test_marked_damage_is_left_out_of_every_fit_unless_asked_in() -> None:
    """A section's marked damage, widened by its margin, is 0 in the moving mask the method gets,
    multiplied with a moving mask the caller gives; ``damage=False`` compares it."""
    from langslice.job.masks import damage_zone

    with slab_job(positions=POSITIONS) as job:
        name = SECTIONS[0]
        place_affine(job, [name])
        still = Still()
        engines.register(job.section(name), still)
        assert still.seen[0]["moving_mask"] is None
        job.mark_damage(job.section(name), ["CTX:left"])
        section = job.section(name)
        zone = damage_zone(section)
        assert zone.any()
        still = Still()
        made = engines.register(section, still)
        assert len(made) == 1 and not made.failed, made.failed
        given = np.asarray(still.seen[0]["moving_mask"])
        assert np.array_equal(given < 0.5, zone)
        still = Still()
        engines.register(section, still, damage=False)
        assert still.seen[0]["moving_mask"] is None
        rows, cols = section.plane.grid_shape
        y, x = np.mgrid[0:rows, 0:cols]
        radius_px = 400.0 / min(section.plane.px_um)
        own = (x - cols / 4) ** 2 + (y - rows / 2) ** 2 > radius_px**2
        assert (~own & ~zone).any() and (own & zone).any()
        still = Still()
        engines.register(section, still, moving_mask=own)
        both = np.asarray(still.seen[0]["moving_mask"])
        assert np.array_equal(both >= 0.5, own & ~zone)
