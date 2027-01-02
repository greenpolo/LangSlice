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
from langslice.core.geometry.registration import RegistrationResult, after_initial, on_fixed_grid
from langslice.core.geometry.transforms import AffineTransform, DisplacementField, Transform
from langslice.core.refusal import RefusedError
from langslice.job.masks import damage_margin_um
from tests.slab_job import POSITIONS, TRUE_PLACEMENT, place_affine, slab_job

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


def test_fit_terms_add_an_outline_channel_and_leave_atlas_far_from_the_tissue_out() -> None:
    """``edge_pull`` adds the tissue and the atlas's brain as a mean-squares channel at its
    weight; ``ignore_atlas_beyond_um`` leaves out, on both sides, what lies further than that
    from the tissue at the start; edge terms without a tissue mask are refused."""
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        width, height = section.fixed_size
        tissue = np.zeros((height, width), bool)
        tissue[:, : width // 3] = True
        still = Still()
        terms = langslice.FitTerms(
            tissue_mask=tissue, edge_pull=3.0, edge_sigma_um=0.0, ignore_atlas_beyond_um=200.0
        )
        assert not engines.register(section, still, terms=terms).failed
        seen = still.seen[0]
        assert tuple(seen["metric"]) == ("mutual_information", "mean_squares")
        assert tuple(seen["weights"]) == (1.0, 3.0)
        assert np.array_equal(seen["fixed"][..., -1] >= 0.5, tissue)
        native = job.atlas.reslice(section.slice_plane, "annotation")
        brain = np.asarray(native.array) > 0
        assert np.array_equal(np.asarray(seen["moving"].array)[..., -1] >= 0.5, brain)
        step_um = section.spacing_mm * 1000.0
        near = mask_of(seen["fixed_mask"])
        assert near is not None and near[:, : width // 3].all()
        assert not near[:, width // 3 + int(250 / step_um) :].any()
        grid = on_fixed_grid(
            Image.from_spacing(seen["fixed"], (section.spacing_mm, section.spacing_mm)),
            seen["moving"],
            initial_transform=seen["initial_transform"],
            moving_mask=seen["moving_mask"],
        )
        assert grid.moving_mask is not None
        assert np.mean(grid.moving_mask == near) > 0.98
        refused = engines.register(section, Still(), terms=langslice.FitTerms(edge_pull=1.0))
        assert "tissue_mask" in refused.failed[0].refusal.message


def test_landmarks_reach_the_method_in_its_images_points_and_back_on_the_fixed_grid() -> None:
    """A landmark row is a fixed image grid pixel and the native atlas pixel it belongs at: the
    method gets them as physical points, and on the fixed grid the atlas point is where the
    placement takes that native pixel back to."""
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        fixed_xy = np.array([[20.0, 30.0], [60.0, 40.0]])
        native_xy = fixed_xy @ TRUE_PLACEMENT[:, :2].T + TRUE_PLACEMENT[:, 2] + [4.0, 0.0]
        rows = np.hstack([fixed_xy, native_xy, [[1.0], [2.0]]])
        still = Still()
        terms = langslice.FitTerms(landmarks=rows)
        assert not engines.register(section, still, terms=terms).failed
        landmarks = still.seen[0]["landmarks"]
        assert np.allclose(landmarks.fixed_points, fixed_xy * section.spacing_mm)
        assert np.allclose(landmarks.weights, [1.0, 2.0])
        grid = on_fixed_grid(
            section.image("preprocessed"),
            still.seen[0]["moving"],
            initial_transform=still.seen[0]["initial_transform"],
            landmarks=landmarks,
        )
        assert grid.landmarks is not None
        shift_px = (grid.landmarks.moving_points - grid.landmarks.fixed_points) / section.spacing_mm
        assert np.allclose(shift_px, [[4.0 / TRUE_PLACEMENT[0, 0], 0.0]] * 2, atol=1e-6)
        bad = engines.register(section, Still(), terms=langslice.FitTerms(landmarks=[[1, 2, 3]]))
        assert "one row per landmark" in bad.failed[0].refusal.message


def test_lost_atlas_falloff_weighs_the_atlas_without_tissue_by_its_distance() -> None:
    """``lost_atlas_falloff_um`` leaves the atlas over the tissue at weight 1 and weighs the
    atlas's brain where there is no tissue by a Gaussian of its distance to the tissue."""
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        width, height = section.fixed_size
        tissue = np.zeros((height, width), bool)
        tissue[:, : width // 3] = True
        still = Still()
        terms = langslice.FitTerms(tissue_mask=tissue, lost_atlas_falloff_um=100.0)
        assert not engines.register(section, still, terms=terms).failed
        seen = still.seen[0]
        assert mask_of(seen["fixed_mask"]) is None
        grid = on_fixed_grid(
            section.image("preprocessed"),
            seen["moving"],
            initial_transform=seen["initial_transform"],
            moving_mask=seen["moving_mask"],
        )
        weight = grid.moving_mask
        assert weight is not None
        step_um = section.spacing_mm * 1000.0
        row = height // 2
        near_col = width // 3 + round(50 / step_um)
        far_col = width // 3 + round(400 / step_um)
        assert np.allclose(weight[1:-1, 1 : width // 3 - 1], 1.0)
        assert 0.6 < weight[row, near_col] < 1.0
        assert weight[row, far_col] < 0.01


def test_fit_terms_refuse_numbers_that_are_no_amount_and_a_tissue_mask_without_tissue() -> None:
    """A FitTerms number that is negative or not finite is refused where it is made, terms that
    are not a FitTerms before any fit, an edge term on an empty tissue mask for its section; an
    outline blur or cutoff wider than the section runs as the widest it can be."""
    for made in (
        lambda: langslice.FitTerms(edge_pull=-1.0),
        lambda: langslice.FitTerms(edge_pull=float("nan")),
        lambda: langslice.FitTerms(edge_sigma_um=-50.0),
        lambda: langslice.FitTerms(ignore_atlas_beyond_um=float("nan")),
        lambda: langslice.FitTerms(lost_atlas_falloff_um=0.0),
        lambda: langslice.FitTerms(lost_atlas_falloff_um=float("inf")),
    ):
        with pytest.raises(RefusedError, match="is a finite number"):
            made()
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [FIRST])
        section = job.section(FIRST)
        width, height = section.fixed_size
        not_terms: Any = {"edge_pull": 3.0}
        with pytest.raises(RefusedError, match="terms is a langslice.FitTerms"):
            engines.register(section, Still(), terms=not_terms)
        empty = np.zeros((height, width), bool)
        for terms in (
            langslice.FitTerms(tissue_mask=empty, edge_pull=3.0),
            langslice.FitTerms(tissue_mask=empty, ignore_atlas_beyond_um=200.0),
            langslice.FitTerms(tissue_mask=empty, lost_atlas_falloff_um=200.0),
        ):
            failed = engines.register(section, Still(), terms=terms).failed
            assert "holds no tissue" in failed[0].refusal.message
        tissue = empty.copy()
        tissue[:, : width // 3] = True
        wide = langslice.FitTerms(
            tissue_mask=tissue, edge_pull=1.0, edge_sigma_um=1e9, ignore_atlas_beyond_um=1e12
        )
        still = Still()
        assert not engines.register(section, still, terms=wide).failed
        assert mask_of(still.seen[0]["fixed_mask"]).all()


def test_one_fit_terms_per_section_reaches_each_section_as_its_own_call_would() -> None:
    """A list of FitTerms, one per section in order, gives each section the inputs its own call
    with its own terms gives (an entry None: no term); a list of another length, or an entry
    that is no FitTerms, is refused before any fit."""
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, SECTIONS)
        sections = [job.section(name) for name in SECTIONS]
        width, height = sections[0].fixed_size
        tissues = []
        for number in range(len(sections)):
            tissue = np.zeros((height, width), bool)
            tissue[:, : width // (number + 2)] = True
            tissues.append(tissue)
        each = [langslice.FitTerms(tissue_mask=t, edge_pull=2.0) for t in tissues[:-1]]
        together = Still()
        assert not engines.register(sections, together, terms=[*each, None]).failed
        for section, terms, seen in zip(sections, [*each, None], together.seen, strict=True):
            alone = Still()
            engines.register(section, alone, terms=terms)
            assert np.array_equal(seen["fixed"], alone.seen[0]["fixed"])
            assert tuple(seen["weights"] or ()) == tuple(alone.seen[0]["weights"] or ())
        assert np.array_equal(together.seen[0]["fixed"][..., -1] >= 0.5, tissues[0])
        assert together.seen[-1]["fixed"].ndim == 2
        for terms, words in (
            (each[:1], "one FitTerms per section"),
            ([*each, "edge"], "is a langslice.FitTerms"),
        ):
            given: Any = terms
            with pytest.raises(RefusedError, match=words):
                engines.register(sections, Still(), terms=given)
