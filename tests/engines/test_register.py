"""``langslice.engines.register`` with methods of the test's own: what a method is handed (the
channels, their weights and metrics, the masks, marked damage left out), a section that fails
failing alone while a method's bug is raised, a held warp as a start, and the method refused
before any fit when it is not one."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

import langslice
from langslice import engines
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationResult, after_initial, on_fixed_grid
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.core.refusal import RefusedError
from langslice.job.masks import damage_margin_um, damage_mask
from tests.allen_slab import STR
from tests.registration_calls import registered
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTIONS = list(POSITIONS)
FIRST = SECTIONS[0]


@dataclass
class Still:
    """A method that records what it is handed and its fixed grid, and moves nothing (or shifts
    by *shift_mm* as a field, answers *answer*, or raises *failure* on its first fit)."""

    seen: list[dict[str, Any]] = field(default_factory=list)
    answer: Any = None
    shift_mm: float | None = None
    failure: Exception | None = None
    parallel_fits: int = 1

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        if self.failure is not None and not self.seen:
            self.seen.append({})
            raise self.failure
        keys = ("initial_transform", "fixed_mask", "moving_mask", "weights")
        grid = on_fixed_grid(fixed, moving, **{key: slots.get(key) for key in keys})
        self.seen.append({**slots, "grid": grid})
        if self.answer is not None:
            return RegistrationResult(self.answer, "Still")
        step: Transform = AffineTransform.identity(2)
        if self.shift_mm is not None:
            displacement = np.zeros((*grid.fixed.shape[:2], 2), dtype=np.float32)
            displacement[..., 0] = self.shift_mm
            step = DisplacementField(grid.field_image(displacement))
        return RegistrationResult(after_initial(slots.get("initial_transform"), step), "Still")


def test_a_method_sees_each_channel_with_its_weight_and_metric_and_a_native_array() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        width, height = section.fixed_size
        painted = np.zeros((height, width), np.float32)
        painted[:, : width // 2] = 1.0
        plane = np.asarray(job.atlas.reslice(section.slice_plane, "nissl").array, np.float32)
        still, by_name = Still(), Still()
        made = engines.register(
            section,
            still,
            fixed=np.stack([np.asarray(section.image("preprocessed").array), painted], -1),
            moving=np.stack([plane, plane], -1),
            weights=[1.0, 2.0],
            metric=["mutual_information", "mean_squares"],
        )
        assert len(made) == 1 and not made.failed, made.failed
        grid = still.seen[0]["grid"]
        assert grid.channels == 2 and np.array_equal(grid.fixed[..., 1], painted)
        assert np.array_equal(grid.moving[..., 1], grid.moving[..., 0])
        assert tuple(still.seen[0]["weights"]) == (1.0, 2.0)
        assert tuple(still.seen[0]["metric"]) == ("mutual_information", "mean_squares")
        engines.register(section, by_name, moving="nissl")
        assert np.array_equal(by_name.seen[0]["grid"].moving[..., 0], grid.moving[..., 0])
        wrong = engines.register(section, Still(), moving=plane[1:])
        assert "native pixels" in str(wrong.failed[0].refusal)


def test_a_method_of_your_own_gives_a_deformation_and_nothing_is_masked_unless_given() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        shifting = Still(shift_mm=0.1)
        made = engines.register(section, shifting)
        assert len(made) == 1 and not made.failed and made[0].warp is not None
        expected_px = 0.1 / section.spacing_mm * section.fixed_to_moving[0, 0]
        moved = (made[0].map - section.native_xy()).reshape(-1, 2).mean(axis=0)
        assert moved[0] == pytest.approx(expected_px, abs=0.05)
        assert abs(moved[1]) < 0.1 * expected_px
        whole, without = Still(), Still()
        registered(section, whole)
        for method in (shifting, whole):
            grid = method.seen[0]["grid"]
            assert grid.fixed_mask is None and grid.moving_mask is None
        striatum = section.plane.mask(job.atlas.regions(["STR"]))
        registered(section, without, moving_mask=~striatum)
        held = np.asarray(without.seen[0]["grid"].moving_mask)
        assert held.size / 2 < held.sum() < held.size
        assert (np.asarray(job.atlas.reslice(section.slice_plane, "annotation").array) == STR).any()


def test_a_section_whose_fit_fails_fails_alone_and_a_methods_bug_is_raised() -> None:
    with slab_job(positions=POSITIONS) as job:
        sections = [job.section(name) for name in SECTIONS]
        made = engines.register(sections, Still(failure=RuntimeError("the engine stopped")))
        assert len(made) == len(SECTIONS) - 1
        assert [failed.section for failed in made.failed] == [FIRST]
        assert "RuntimeError: the engine stopped" in made.failed[0].refusal.message
        with pytest.raises(AttributeError):
            engines.register(sections[0], Still(failure=AttributeError("a typo")))
        wrong = engines.register(sections[0], Still(), moving=np.zeros((5, 7)))
        assert "a moving array is a volume" in wrong.failed[0].refusal.message
        unmade = engines.register(sections[:2], Still(answer=object()))
        assert not unmade and len(unmade.failed) == 2
        assert "did not become a registration" in unmade.failed[0].refusal.message


@pytest.mark.parametrize(
    ("method", "words"),
    [
        ("elastix", "got 'elastix'"),
        (langslice.ElastixAffineRegistration, "ElastixAffineRegistration()"),
        ({FIRST: langslice.ElastixAffineRegistration()}, "got dict"),
    ],
    ids=["a name", "the class", "a dict"],
)
def test_a_method_without_register_is_refused_before_any_fit(method: Any, words: str) -> None:
    with slab_job() as job, pytest.raises(RefusedError, match=re.escape(words)):
        engines.register(job.section(FIRST), method)


def test_a_held_warp_is_a_start_and_a_scripts_own_transform_is_a_result() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        linear = section.native_xy(warp="linear")
        rows, cols = linear.shape[:2]
        yy, xx = np.mgrid[0:rows, 0:cols]
        bump = np.exp(-(((yy - rows / 2) / (rows / 6)) ** 2 + ((xx - cols / 2) / (cols / 6)) ** 2))
        assert job.write([section.deformation_from(linear + bump[..., None] * [4.0, -3.0])]).ok
        held = job.section(FIRST).native_xy()
        assert not np.allclose(held, linear, atol=0.5)
        made = engines.register(job.section(FIRST), Still(), initial_transform="current")
        assert len(made) == 1 and not made.failed, made.failed
        assert np.allclose(made[0].map, held, atol=0.05)
        placement = section.transform()
        own = section.registration_from(placement)
        result = section.registration_from(RegistrationResult(placement, "script"))
        assert own.transform is not None and result.transform is not None
        own_mm, result_mm = own.transform.fraction_to_plane_mm, result.transform.fraction_to_plane_mm
        assert np.allclose(own_mm, result_mm)
        assert own.transform.kind == "script"
        with pytest.raises(RefusedError, match="result is a RegistrationResult"):
            section.registration_from(np.eye(3))


def test_marked_damage_is_left_out_of_every_fit_unless_asked_in() -> None:
    """Marked damage, widened by its margin, is 0 in the moving mask the method gets, multiplied
    with a moving mask the caller gives; ``damage=False`` compares it."""
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        still = Still()
        engines.register(job.section(FIRST), still)
        job.mark_damage(job.section(FIRST), ["CTX:left"])
        section = job.section(FIRST)
        zone = damage_mask(section, margin_um=damage_margin_um(section))
        rows, cols = section.plane.grid_shape
        y, x = np.mgrid[0:rows, 0:cols]
        own = (x - cols / 4) ** 2 + (y - rows / 2) ** 2 > (400.0 / min(section.plane.px_um)) ** 2
        assert zone.any() and (~own & ~zone).any() and (own & zone).any()
        damaged, undamaged, both = Still(), Still(), Still()
        assert not engines.register(section, damaged).failed
        engines.register(section, undamaged, damage=False)
        engines.register(section, both, moving_mask=own)
        assert still.seen[0]["moving_mask"] is None and undamaged.seen[0]["moving_mask"] is None
        assert np.array_equal(np.asarray(damaged.seen[0]["moving_mask"].array) < 0.5, zone)
        assert np.array_equal(np.asarray(both.seen[0]["moving_mask"].array) >= 0.5, own & ~zone)
