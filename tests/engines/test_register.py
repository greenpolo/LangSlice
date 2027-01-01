"""``langslice.register`` with a method of the test's own: what the method is handed (the
channels with their weights and metrics, the masks, marked damage left out), its field becoming
a deformation, a section that fails failing alone while a method's bug is raised, a held warp as
a start, and the method refused before any fit when it is not one."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

import langslice
from langslice import engines
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import RegistrationResult, after_initial
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.core.refusal import RefusedError
from langslice.job.masks import damage_margin_um
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTIONS = list(POSITIONS)
FIRST = SECTIONS[0]


@dataclass
class Still:
    """A method that records what it is handed and moves nothing, or moves *shift_mm* right as a
    field, answers *answer*, or raises *failure* on its first fit."""

    seen: list[dict[str, Any]] = field(default_factory=list)
    answer: object = None
    shift_mm: float = 0.0
    failure: Exception | None = None
    parallel_fits: int = 1

    def register(self, fixed: Image, moving: Image, **slots: Any) -> RegistrationResult:
        self.seen.append({"fixed": np.asarray(fixed.array), "moving": moving, **slots})
        if self.failure is not None and len(self.seen) == 1:
            raise self.failure
        if self.answer is not None:
            return RegistrationResult(self.answer, "Still")
        step: Transform = AffineTransform.identity(2)
        if self.shift_mm:
            moved = np.zeros((*fixed.shape[:2], 2), np.float32)
            moved[..., 0] = self.shift_mm
            step = DisplacementField(Image.from_spacing(moved, fixed.spacing, fixed.origin))
        return RegistrationResult(after_initial(slots.get("initial_transform"), step), "Still")


def mask_of(slot: Any) -> np.ndarray | None:
    return None if slot is None else np.asarray(getattr(slot, "array", slot)) >= 0.5


def test_a_method_sees_each_channel_weight_metric_and_mask_and_its_field_is_a_warp() -> None:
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
        seen = still.seen[0]
        assert np.array_equal(seen["fixed"][..., 1], painted)
        assert np.array_equal(np.asarray(seen["moving"].array)[..., 1], plane)
        assert tuple(seen["weights"]) == (1.0, 2.0)
        assert tuple(seen["metric"]) == ("mutual_information", "mean_squares")
        assert mask_of(seen["fixed_mask"]) is None and mask_of(seen["moving_mask"]) is None
        engines.register(section, by_name, moving="nissl")
        assert np.array_equal(np.asarray(by_name.seen[0]["moving"].array), plane)
        assert "native pixels" in str(engines.register(section, Still(), moving=plane[1:]).failed)
        striatum = section.plane.mask(job.atlas.regions(["STR"]))
        masked = Still()
        engines.register(section, masked, moving_mask=~striatum)
        assert np.array_equal(mask_of(masked.seen[0]["moving_mask"]), ~striatum)
        shifted = engines.register(section, Still(shift_mm=0.1))
        assert len(shifted) == 1 and shifted[0].warp is not None
        moved = (shifted[0].map - section.native_xy()).reshape(-1, 2).mean(axis=0)
        expected_px = 0.1 / section.spacing_mm * section.fixed_to_moving[0, 0]
        assert moved[0] == pytest.approx(expected_px, abs=0.05) and abs(moved[1]) < 0.1
        bent = section.native_xy(warp="linear") + np.array([4.0, -3.0])
        assert job.write([section.deformation_from(bent)]).ok
        held = engines.register(job.section(FIRST), Still(), initial_transform="current")
        assert np.allclose(held[0].map, bent, atol=0.05)


def test_a_section_whose_fit_fails_fails_alone_and_a_methods_bug_is_raised() -> None:
    with slab_job(positions=POSITIONS) as job:
        sections = job.sections
        made = engines.register(sections, Still(failure=RuntimeError("the engine stopped")))
        assert len(made) == len(SECTIONS) - 1 and [one.section for one in made.failed] == [FIRST]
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


def test_marked_damage_is_left_out_of_every_fit_unless_asked_in() -> None:
    """Marked damage, widened by its margin, is left out of the moving mask the method gets,
    and out of a moving mask the caller gives; ``damage=False`` compares it."""
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        job.mark_damage(job.section(FIRST), ["CTX:left"])
        section = job.section(FIRST)
        zone = langslice.damage_mask(section, margin_um=damage_margin_um(section))
        rows, cols = section.plane.grid_shape
        y, x = np.mgrid[0:rows, 0:cols]
        own = (x - cols / 4) ** 2 + (y - rows / 2) ** 2 > (400.0 / min(section.plane.px_um)) ** 2
        assert zone.any() and (~own & ~zone).any() and (own & zone).any()
        damaged, undamaged, both = Still(), Still(), Still()
        assert not engines.register(section, damaged).failed
        engines.register(section, undamaged, damage=False)
        engines.register(section, both, moving_mask=own)
        assert mask_of(undamaged.seen[0]["moving_mask"]) is None
        assert np.array_equal(mask_of(damaged.seen[0]["moving_mask"]), ~zone)
        assert np.array_equal(mask_of(both.seen[0]["moving_mask"]), own & ~zone)
