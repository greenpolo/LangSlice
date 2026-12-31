"""``langslice.engines.stackfit`` search pieces: class shares from the sampler,
the stain a class map explains, every section fitted at candidate planes at
once, and one candidate per section chosen in cutting order."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import torch
from scipy import ndimage

from langslice.core.atlas.extent import EXTENT_SHARE
from langslice.core.atlas.sampler import AtlasSample
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import stackfit
from langslice.engines.stackfit.search import SEARCH, PairImages
from tests.allen_slab import PLANES, VOXEL_MM, in_region, plane_labels, plane_of
from tests.slab_job import POSITIONS, fit_affine, place_affine, slab_job

TRUTH_MM = list(POSITIONS.values())
MIDLINE_COLUMN = 114
"""The slab's midline in native columns: the atlas is ``asr``, so a column past it is on the
animal's left."""


def test_class_shares_are_the_regions_under_the_points() -> None:
    with slab_job(positions=POSITIONS) as job:
        classes = job.atlas.regions(["STR", "TH"])
        sampler = job.atlas.sampler(device="cpu", classes=classes)
        plane = job.atlas.planes(1.0)
        y, x = np.mgrid[10:150:5, 10:220:5]
        xy = np.stack([x, y], axis=-1).astype(np.float64)
        labels = plane.sample("annotation", xy=xy)
        shares = sampler(torch.as_tensor(plane.points_um(xy), dtype=torch.float32)).classes
        assert shares is not None and shares.shape == (*labels.shape, 2)
        for k, name in enumerate(["STR", "TH"]):
            members = np.isin(labels, job.atlas.regions(name).ids)
            assert members.any()
            assert float(shares[..., k].numpy()[members].mean()) > 0.9
            assert float(shares[..., k].numpy()[~members].mean()) < 0.1


def test_a_stain_made_of_the_classes_is_explained_and_noise_is_not() -> None:
    generator = torch.Generator().manual_seed(3)
    classes = torch.zeros(2, 16, 16, 3)
    classes[:, :, :5, 0] = 1.0
    classes[:, :, 5:11, 1] = 1.0
    classes[:, :, 11:, 2] = 1.0
    brightness = torch.tensor([0.2, 0.9, 0.5])
    made = (classes * brightness).sum(dim=-1)[:, None]
    noise = torch.rand(2, 1, 16, 16, generator=generator)
    weight = torch.ones(2, 1, 16, 16)
    assert float(stackfit.losses.unexplained(made, classes, weight).max()) < 1e-3
    assert float(stackfit.losses.unexplained(noise, classes, weight).min()) > 0.8


@pytest.mark.slow
def test_candidate_planes_find_the_plane_and_bring_a_moved_section_back() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        truth = np.stack([section.fixed_to_moving for section in sections])
        moved = sections[0].fixed_to_moving.copy()
        moved[:, 2] += [8.0, -6.0]
        assert job.write([sections[0].transform_from(moved)]).ok
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        fits = stackfit.fit_at_planes(
            sections,
            images,
            sampler,
            positions_mm=TRUTH_MM,
            settings=replace(SEARCH, iterations=150),
        )
        assert fits.loss.shape == (3, 3)
        assert fits.best().tolist() == [0, 1, 2]
        rivals = np.where(np.eye(3, dtype=bool), np.inf, fits.loss).min(axis=1)
        assert (fits.loss.min(axis=1) < 0.4 * rivals).all()
        assert float(np.abs(fits.affine[0, 0, :, 2] - truth[0, :, 2]).max()) < 2.0
        backwards = fits.registrations([2, 1, 0])
        assert [registration.position_mm for registration in backwards[::2]] == pytest.approx(
            TRUTH_MM[::-1]
        )
        written = job.write(fits.registrations(), angles=(0.0, 0.0))
        assert written.ok
        assert [section.position_mm for section in job.sections] == pytest.approx(TRUTH_MM)


def test_the_ordered_choice_keeps_the_order_and_the_spacing() -> None:
    positions = np.array([1.0, 2.0, 3.0, 4.0])
    cost = np.array(
        [
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.9, 1.0],
            [1.0, 1.0, 1.0, 0.0],
        ]
    )
    free = stackfit.ordered_choice(cost, positions)
    assert free.tolist() == [0, 1, 2, 3]
    assert (np.diff(positions[free]) > 0).all()
    spaced = stackfit.ordered_choice(cost[:2], positions, spacing_mm=1.0, spacing_weight=10.0)
    assert spaced.tolist() == [0, 1]
    falling = cost[[1, 0]]
    assert stackfit.ordered_choice(falling, positions, descending=True).tolist() == [3, 0]


def plane_counts(acronym: str, columns: slice = slice(None)) -> np.ndarray:
    """The voxels of *acronym* on each coronal plane of the slab, within *columns*."""
    return np.array(
        [int(in_region(plane_labels(i)[:, columns], acronym).sum()) for i in range(PLANES)]
    )


def filled_mm(counts: np.ndarray) -> tuple[float, float]:
    """The first and last plane holding at least 1% of the fullest plane's voxels."""
    kept = np.nonzero(counts >= EXTENT_SHARE * counts.max())[0]
    return kept[0] * VOXEL_MM, kept[-1] * VOXEL_MM


def test_region_extents_are_the_first_and_last_planes_that_cut_them() -> None:
    with slab_job(positions=POSITIONS) as job:
        extents = job.atlas.extents(["STR", "TH", "CTX:left", "CTX:right"])
        for extent, acronym in zip(extents[:2], ["STR", "TH"], strict=True):
            counts = plane_counts(acronym)
            assert extent.voxels == counts.sum()
            assert (extent.first_mm, extent.last_mm) == pytest.approx(filled_mm(counts), abs=1e-6)
        assert extents[1].first_mm > 0.4 and extents[1].first_mm - extents[0].first_mm > 0.4
        for extent in extents[2:]:
            assert extent.voxels > 0
            assert extent.first_mm <= extent.last_mm
        left_columns, right_columns = slice(MIDLINE_COLUMN, 228), slice(0, MIDLINE_COLUMN)
        sided = job.atlas.extents(["TH:left", "TH:right", "CB:left", "CB"])
        for extent, columns in zip(sided[:2], [left_columns, right_columns], strict=True):
            counts = plane_counts("TH", columns)
            assert extent.voxels == counts.sum()
            assert (extent.first_mm, extent.last_mm) == pytest.approx(filled_mm(counts), abs=1e-6)
        assert sided[0].voxels + sided[1].voxels == extents[1].voxels
        assert sided[0].voxels != sided[1].voxels
        for absent in sided[2:]:
            assert absent.voxels == 0 and np.isnan(absent.first_mm) and np.isnan(absent.last_mm)
        tilted = job.atlas.extents("TH", pitch_deg=10.0)[0]
        assert tilted.voxels == extents[1].voxels
        assert tilted.last_mm - tilted.first_mm > extents[1].last_mm - extents[1].first_mm


@pytest.mark.slow
def test_tissue_pieces_and_what_the_tissue_covers_of_each_region() -> None:
    from langslice.job.masks import SectionMask

    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        section = job.section("s1.png")
        width, height = section.fixed_size
        grey = section.image("preprocessed").array
        whole = SectionMask.from_array(section, grey < 200.0)
        pieces = SectionMask.pieces(section, whole, min_area_mm2=0.05)
        assert len(pieces) == 1 and pieces[0].section_id == section.id
        assert np.array_equal(pieces[0].weights > 0.5, whole.weights > 0.5)
        regions = job.atlas.regions(["CTX", "STR"])
        full = section.coverage(regions, tissue=np.ones((height, width), np.float32))
        bare = section.coverage(regions, tissue=np.zeros((height, width), np.float32))
        assert [c.name for c in full] == ["CTX", "STR"]
        assert [c.covered for c in full] == [1.0, 1.0]
        assert [c.covered for c in bare] == [0.0, 0.0]
        assert full[0].area_mm2 > full[1].area_mm2 > 0.0
        assert [c.area_mm2 for c in bare] == [c.area_mm2 for c in full]
        sided = section.coverage(job.atlas.regions(["STR:left", "STR:right", "CB"]), tissue=whole)
        assert sided[0].area_mm2 > 0.0 and sided[1].area_mm2 > 0.0
        assert sided[0].area_mm2 + sided[1].area_mm2 == pytest.approx(full[1].area_mm2)
        assert sided[2].area_mm2 == 0.0 and np.isnan(sided[2].covered)
        native_x = section.native_xy()[..., 0]
        animal_left = (whole.weights * (native_x > MIDLINE_COLUMN + 2)).astype(np.float32)
        animal_right = (whole.weights * (native_x < MIDLINE_COLUMN - 2)).astype(np.float32)
        one_side = job.atlas.regions(["STR:left", "STR:right"])
        on_left = section.coverage(one_side, tissue=animal_left)
        on_right = section.coverage(one_side, tissue=animal_right)
        assert [c.covered for c in on_left] == pytest.approx([1.0, 0.0], abs=0.02)
        assert [c.covered for c in on_right] == pytest.approx([0.0, 1.0], abs=0.02)


@pytest.mark.slow
def test_each_piece_is_carried_by_its_own_map_and_the_ground_between_is_blended() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        section = job.section("s1.png")
        width, height = section.fixed_size
        held = section.fixed_to_moving
        shifted = held.copy()
        shifted[:, 2] += [4.0, -3.0]
        left = np.zeros((height, width), np.float32)
        left[:, : width // 4] = 1.0
        right = np.zeros((height, width), np.float32)
        right[:, 3 * width // 4 :] = 1.0
        registration = section.pieces_deformation([(left, shifted), (right, held)])
        assert registration.deformation is not None
        y, x = np.mgrid[0:height, 0:width].astype(np.float64)
        ones = np.ones_like(x)
        carried = np.stack([x, y, ones], axis=-1) @ shifted.T
        stayed = np.stack([x, y, ones], axis=-1) @ held.T
        made = np.asarray(registration.map)
        assert np.allclose(made[:, : width // 4], carried[:, : width // 4], atol=1e-3)
        assert np.allclose(made[:, 3 * width // 4 :], stayed[:, 3 * width // 4 :], atol=1e-3)
        middle = made[:, width // 2]
        assert (middle[:, 0] > stayed[:, width // 2, 0]).all()
        assert (middle[:, 0] < carried[:, width // 2, 0]).all()
        assert job.write([registration]).ok
        for moves, why in (
            ([], "at least one"),
            ([(left, np.eye(2))], "2x3"),
            ([(left, np.full((2, 3), np.nan))], "finite"),
        ):
            with pytest.raises(RefusedError, match=why) as refused:
                section.pieces_deformation(moves)
            assert refused.value.code == RefusalCode.BAD_ARGUMENT


@pytest.mark.slow
def test_search_depths_keeps_one_stack_size_and_orders_the_sections() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0, device=sampler.device)
        found = stackfit.search_depths(
            sections,
            images,
            sampler,
            positions_mm=[0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8],
            settings=replace(SEARCH, iterations=40),
            search=stackfit.DepthSearchSettings(scales=(0.9, 1.0, 1.1)),
        )
        assert found.scale in found.scales
        assert found.scale == pytest.approx(1.0)
        assert len(found.scales) == len(found.totals) == len(found.fits)
        assert found.totals[found.scales.index(found.scale)] == min(found.totals)
        assert np.allclose(found.positions_mm, TRUTH_MM, atol=1e-4)
        registrations = found.registrations()
        assert len(registrations) == 2 * len(sections)
        assert [registration.position_mm for registration in registrations[::2]] == pytest.approx(
            TRUTH_MM
        )


def test_a_step_size_for_each_gap_picks_the_candidates_one_gap_apart() -> None:
    steps = stackfit.ordered_choice(np.zeros((3, 4)), [0.0, 1.0, 2.0, 3.0], spacing_mm=[1.0, 2.0])
    assert steps.tolist() == [0, 1, 3]
    falling = stackfit.ordered_choice(
        np.zeros((3, 4)), [0.0, 1.0, 2.0, 3.0], spacing_mm=[2.0, 1.0], descending=True
    )
    assert falling.tolist() == [3, 1, 0]


def test_candidates_that_cannot_be_put_in_order_are_refused() -> None:
    with pytest.raises(ValueError, match="no candidates put the sections in order"):
        stackfit.ordered_choice(np.zeros((2, 1)), [1.0])


def ellipse(
    section_size: tuple[int, int], centre: tuple[float, float], axes: tuple[float, float]
) -> np.ndarray:
    width, height = section_size
    y, x = np.mgrid[0:height, 0:width].astype(np.float64)
    inside = ((x - centre[0]) / axes[0]) ** 2 + ((y - centre[1]) / axes[1]) ** 2 <= 1.0
    return inside.astype(np.float32)


def centroid(mask: np.ndarray) -> tuple[float, float]:
    rows, cols = np.nonzero(mask)
    return float(cols.mean()), float(rows.mean())


def turn_deg(matrix: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))


def test_initial_transform_puts_the_tissue_on_its_regions() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = job.sections[0]
        whole = section.initial_transform()
        sized = section.initial_transform(size=1.1, turn=False)
        for registration in (whole, sized):
            assert registration.matrix is not None
            assert np.all(np.isfinite(registration.matrix))
        physical = section.spacing_um / float(np.sqrt(np.prod(section.plane.px_um)))
        assert np.isclose(np.sqrt(abs(np.linalg.det(sized.matrix[:2, :2]))), 1.1 * physical)
        assert job.write([whole]).ok

        flat = ellipse(section.fixed_size, (100.0, 90.0), (60.0, 25.0))
        upright = ellipse(section.fixed_size, (100.0, 90.0), (25.0, 60.0))
        first_plane = plane_of(section.position_mm)
        cortex = in_region(plane_labels(first_plane), "CTX")
        on_cortex = section.initial_transform(["CTX"], tissue=flat)
        turned = section.initial_transform(["CTX"], tissue=upright)
        held = section.initial_transform(["CTX"], tissue=upright, turn=False)
        for registration in (on_cortex, turned, held):
            landed = registration.matrix @ np.array([100.0, 90.0, 1.0])
            assert np.allclose(landed[:2], centroid(cortex), atol=1.0)
        assert abs(turn_deg(on_cortex.matrix)) < 5.0
        assert abs(abs(turn_deg(turned.matrix)) - 90.0) < 10.0
        assert abs(turn_deg(held.matrix)) < 1e-6

        later = section.initial_transform(["HY"], tissue=flat, position_mm=1.4)
        earlier = section.initial_transform(["HY"], tissue=flat)
        for registration, plane in ((later, plane_of(1.4)), (earlier, first_plane)):
            landed = registration.matrix @ np.array([100.0, 90.0, 1.0])
            assert np.allclose(landed[:2], centroid(in_region(plane_labels(plane), "HY")), atol=0.6)
        assert later.at_position_mm == 1.4
        with pytest.raises(RefusedError) as empty:
            section.initial_transform(["CTX"], tissue=np.zeros_like(flat))
        assert empty.value.code == RefusalCode.PRECONDITION
        assert "tissue is empty" in str(empty.value)


@pytest.mark.slow
def test_search_angles_searches_depths_once_and_fits_the_other_angles_near_that_path() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        search = stackfit.DepthSearchSettings(scales=(0.9, 1.1), angle_window_mm=0.3)
        options = {
            "positions_mm": [0.6, 0.8, 1.0, 1.2, 1.4],
            "settings": replace(SEARCH, iterations=20),
            "search": search,
        }
        angles = [(-4.0, 3.0), (0.0, 0.0), (4.0, -3.0)]
        swept = stackfit.search_angles(sections, images, sampler, angles=angles, **options)
        assert swept.angles == angles and len(swept.searches) == 3 and swept.reference == 1
        assert swept.best == swept.reference == 1
        assert swept.totals[1] < 0.25 * min(swept.totals[0], swept.totals[2])
        alone = stackfit.search_depths(sections, images, sampler, **options)
        path = alone.positions_mm
        assert np.allclose(path, TRUTH_MM, atol=1e-4)
        for (pitch, yaw), found in zip(angles, swept.searches, strict=True):
            assert round(alone.scale, 4) in found.scales
            fits = found.kept
            far = np.abs(fits.positions_mm - path[:, None]) > search.angle_window_mm + 1e-9
            assert np.isinf(fits.loss[far]).all() and np.isfinite(fits.loss[~far]).all()
            assert np.allclose(fits.pitch_deg, pitch) and np.allclose(fits.yaw_deg, yaw)


@pytest.mark.slow
def test_a_loss_that_does_not_give_one_value_per_pair_is_refused() -> None:
    import pytest

    from langslice.core.refusal import RefusalCode, RefusedError

    def broadcast(sample: AtlasSample, images: PairImages) -> torch.Tensor:
        return stackfit.losses.outline(sample.inside, images.tissue, images.background)

    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        with pytest.raises(RefusedError) as refused:
            stackfit.fit_at_planes(
                sections, images, sampler, positions_mm=[0.1, 0.2], metric=broadcast
            )
        assert refused.value.code is RefusalCode.BAD_ARGUMENT
        assert "[:, None]" in refused.value.message


def _masked_ncc(a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    axes = (-1, -2, -3)
    total = weight.sum(dim=axes, keepdim=True).clamp_min(1.0)
    da = a - (a * weight).sum(dim=axes, keepdim=True) / total
    db = b - (b * weight).sum(dim=axes, keepdim=True) / total
    cross = (weight * da * db).sum(dim=axes)
    spread = (weight * da.square()).sum(dim=axes) * (weight * db.square()).sum(dim=axes)
    return cross / spread.clamp_min(1e-8).sqrt()


def test_correlation_and_its_gradient_are_the_masked_ncc_of_the_bands() -> None:
    generator = torch.Generator().manual_seed(5)
    section = torch.rand(3, 1, 24, 30, generator=generator, dtype=torch.float64)
    atlas = torch.rand(3, 1, 24, 30, generator=generator, dtype=torch.float64)
    weight = (torch.rand(3, 1, 24, 30, generator=generator, dtype=torch.float64) > 0.3).double()

    def pooled(image: torch.Tensor, width: int) -> torch.Tensor:
        return torch.nn.functional.avg_pool2d(image, width, 1, width // 2, count_include_pad=False)

    def direct(image: torch.Tensor) -> torch.Tensor:
        own = section - pooled(section * weight, 9) / pooled(weight, 9).clamp_min(0.1)
        band = image - pooled(image * weight, 9) / pooled(weight, 9).clamp_min(0.1)
        scores = [
            _masked_ncc(own, band, weight),
            _masked_ncc(pooled(own, 3), pooled(band, 3), weight),
        ]
        return torch.stack(scores).mean(dim=0)

    moving = atlas.clone().requires_grad_(True)
    found = stackfit.losses.correlation(section, moving, weight, blurs=(1, 3), high_pass=9)
    (found_grad,) = torch.autograd.grad(found.sum(), moving)
    expected_input = atlas.clone().requires_grad_(True)
    expected = direct(expected_input)
    (expected_grad,) = torch.autograd.grad(expected.sum(), expected_input)
    assert torch.allclose(found, expected, atol=1e-10)
    assert torch.allclose(found_grad, expected_grad, atol=1e-10)
    reference = stackfit.losses.CorrelationReference(section, weight, blurs=(1, 3), high_pass=9)
    assert torch.allclose(reference.correlation(atlas), expected.detach(), atol=1e-10)


def _weight_of(kind: str, generator: torch.Generator) -> torch.Tensor:
    weight = torch.zeros(6, 1, 29, 35, dtype=torch.float64)
    if kind == "inner rectangle":
        weight[:, :, 3:-4, 2:-5] = 1.0
    elif kind == "rectangle on the edge":
        weight[:, :, :-3, 2:] = 1.0
    else:
        weight = torch.rand(6, 1, 29, 35, generator=generator, dtype=torch.float64)
    return weight


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("kind", ["inner rectangle", "rectangle on the edge", "soft"])
@pytest.mark.parametrize(
    "rows",
    [
        [2] * 70,
        [0, 0, 1, 1, 4, 4, 5, 5],
        [1] * 66 + [3] * 2 + [5] * 4,
        [3, 0, 5, 1, 1, 2, 0, 4],
        [0, 0] + [k % 6 for k in range(1, 40)],
    ],
)
def test_the_default_reference_is_the_default_metric_and_its_gradient(
    masked: bool, kind: str, rows: list[int]
) -> None:
    generator = torch.Generator().manual_seed(7)
    stain = torch.rand(6, 1, 29, 35, generator=generator, dtype=torch.float64)
    valid = _weight_of(kind, generator)
    tissue = (
        (torch.rand(6, 1, 29, 35, generator=generator, dtype=torch.float64) > 0.3).double()
        if masked
        else torch.ones_like(stain)
    )
    background = 1.0 - tissue
    index = torch.as_tensor(rows)
    starts = [k for k in range(len(rows)) if k == 0 or rows[k] != rows[k - 1]]
    runs = tuple(
        (rows[low], low, high) for low, high in zip(starts, [*starts[1:], len(rows)], strict=True)
    )
    template = torch.rand(len(rows), 1, 29, 35, generator=generator, dtype=torch.float64)
    inside = torch.rand(len(rows), 1, 29, 35, generator=generator, dtype=torch.float64)
    spread = torch.linspace(1.0, 2.0, len(rows), dtype=torch.float64)

    def metric(atlas: torch.Tensor, atlas_inside: torch.Tensor) -> torch.Tensor:
        compared = (tissue * valid)[index]
        contrast = stackfit.losses.CorrelationReference(
            stain[index], compared, blurs=(1, 3), high_pass=9
        )
        inner = 0.3 * (1.0 - contrast.correlation(atlas))
        if masked:
            return stackfit.losses.outline(atlas_inside, tissue[index], background[index]) + inner
        whole = stackfit.losses.CorrelationReference(stain[index], compared, blurs=(1, 3, 9))
        return 1.0 - whole.correlation(atlas) + inner

    reference = stackfit.losses.DefaultReference(stain, tissue, background, valid, masked=masked)
    view = reference.for_batch(index, runs)
    expected_atlas = template.clone().requires_grad_(True)
    expected_inside = inside.clone().requires_grad_(True)
    expected = metric(expected_atlas, expected_inside)
    expected_grads = torch.autograd.grad(
        (expected * spread).sum(), [expected_atlas, expected_inside], allow_unused=True
    )
    found_atlas = template.clone().requires_grad_(True)
    found_inside = inside.clone().requires_grad_(True)
    found = (
        reference.masked_loss(found_inside, found_atlas, view, 0.3)
        if masked
        else reference.unmasked_loss(found_atlas, view, 0.3)
    )
    found_grads = torch.autograd.grad(
        (found * spread).sum(), [found_atlas, found_inside], allow_unused=True
    )
    assert torch.allclose(found, expected, atol=1e-10)
    assert torch.allclose(found_grads[0], expected_grads[0], atol=1e-10)
    if masked:
        assert torch.allclose(found_grads[1], expected_grads[1], atol=1e-10)


def test_ordered_slack_is_zero_on_the_best_path_and_the_extra_cost_elsewhere() -> None:
    generator = np.random.default_rng(4)
    cost = generator.random((5, 6))
    positions = np.arange(6.0)
    options: dict[str, Any] = {"spacing_mm": 1.0, "spacing_weight": 0.5}
    chosen = stackfit.ordered_choice(cost, positions, **options)
    slack = stackfit.ordered_slack(cost, positions, **options)
    assert np.allclose(slack[np.arange(5), chosen], 0.0)
    assert (slack >= -1e-9).all()
    for i, k in [(0, 0), (2, 4), (4, 5)]:
        if not np.isfinite(slack[i, k]):
            continue
        forced = cost.copy()
        forced[i] = np.inf
        forced[i, k] = cost[i, k]
        path = stackfit.ordered_choice(forced, positions, **options)
        steps = np.diff(positions[path])
        total = cost[np.arange(5), path].sum() + 0.5 * np.square(steps - 1.0).sum()
        best_steps = np.diff(positions[chosen])
        best = cost[np.arange(5), chosen].sum() + 0.5 * np.square(best_steps - 1.0).sum()
        assert np.isclose(slack[i, k], total - best)


@pytest.mark.slow
def test_two_pass_search_refits_near_the_coarse_path_and_extends_the_sizes() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=25.0)
        candidates = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
        search = stackfit.DepthSearchSettings(
            scales=(0.6, 0.7), coarse_um=50.0, window_mm=0.05, slack_floor=0.0, slack=0.0
        )
        found = stackfit.search_depths(
            sections,
            images,
            sampler,
            positions_mm=candidates,
            settings=replace(SEARCH, iterations=20),
            search=search,
        )
        assert found.coarse_scales and max(found.coarse_scales) > 0.7
        assert set(found.scales) <= set(found.coarse_scales)
        assert np.all(np.diff(found.positions_mm) > 0)
        loss = found.kept.loss
        assert (
            np.isinf(loss).any() and np.isfinite(loss[np.arange(len(sections)), found.choice]).all()
        )
        single = stackfit.search_depths(
            sections,
            images,
            sampler,
            positions_mm=candidates,
            settings=replace(SEARCH, iterations=20),
            search=replace(search, coarse_um=None),
        )
        assert not single.coarse_scales and np.isfinite(single.kept.loss).all()


def test_the_ordered_cost_counts_the_spacing_the_choice_makes() -> None:
    cost = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    positions = np.array([0.0, 1.0, 3.0])
    options: dict[str, Any] = {"spacing_mm": 1.0, "spacing_weight": 2.0}
    choice = stackfit.ordered_choice(cost, positions, **options)
    found = stackfit.ordered_cost(cost, positions, choice, **options)
    steps = np.diff(positions[choice])
    expected = cost[np.arange(3), choice].sum() + 2.0 * np.square(steps - 1.0).sum()
    assert np.isclose(found, expected)
    assert stackfit.ordered_cost(cost, positions, [2, 1, 0]) == np.inf


@pytest.mark.slow
def test_a_fit_started_from_earlier_fits_keeps_them_and_a_zero_map_starts_on_the_centre() -> None:
    """A warm start keeps each earlier map's turn, stretch and the tissue point
    it holds still, sized to the prior as every pair is: the start is the
    earlier map scaled about one point of the section, the same point at both
    candidates."""
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        options = {"positions_mm": [0.6, 1.0], "settings": replace(SEARCH, iterations=30)}
        first = stackfit.fit_at_planes(sections, images, sampler, **options)
        held = first.affine.copy()
        held[0, 1] = 0.0
        still = replace(SEARCH, iterations=0)
        again = stackfit.fit_at_planes(
            sections,
            images,
            sampler,
            positions_mm=[0.6, 1.0],
            settings=still,
            initial_transform=held,
        )
        cold = stackfit.fit_at_planes(
            sections, images, sampler, positions_mm=[0.6, 1.0], settings=still
        )
        for k, section in enumerate(sections[1:], start=1):
            prior = section.spacing_um / float(np.sqrt(np.prod(section.plane.px_um)))
            resized = prior / np.sqrt(np.abs(np.linalg.det(first.affine[k, :, :, :2])))
            for kept, started, ratio in zip(first.affine[k], again.affine[k], resized, strict=True):
                assert np.allclose(started[:, :2], ratio * kept[:, :2], rtol=1e-4)
            most = int(np.argmax(np.abs(1.0 - resized)))
            kept, started = first.affine[k, most], again.affine[k, most]
            centre = np.append(
                np.linalg.solve((1.0 - resized[most]) * kept[:, :2], started[:, 2] - kept[:, 2]),
                1.0,
            )
            for kept, started in zip(first.affine[k], again.affine[k], strict=True):
                assert np.allclose(started @ centre, kept @ centre, atol=0.5)
        assert np.allclose(again.affine[0, 1], cold.affine[0, 1], atol=1e-3)


@pytest.mark.slow
def test_a_long_fit_tells_its_progress_on_standard_error(capsys: Any) -> None:
    from unittest import mock

    from langslice.engines.stackfit import search

    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        with mock.patch.object(
            search, "TELLING", search.TELLING.__class__(every_s=0.0, quiet_s=0.0)
        ):
            stackfit.fit_at_planes(
                sections,
                images,
                sampler,
                positions_mm=[0.1, 0.15, 0.2],
                pairs_per_batch=4,
                settings=replace(SEARCH, iterations=5),
            )
        told = capsys.readouterr().err.splitlines()
        lines = [line for line in told if line.startswith("[stackfit] fit_at_planes")]
        assert "9 pairs of 3 sections" in lines[0] and "3 batches of 5 steps" in lines[0]
        assert any("batch 2/3" in line and "s left" in line for line in lines)
        assert lines[-1].startswith("[stackfit] fit_at_planes: done, 3 batches")


@pytest.mark.slow
def test_each_batch_takes_what_the_card_has_free_when_it_starts() -> None:
    from unittest import mock

    from langslice.engines.stackfit import search

    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        pixels = int(images.stain.shape[-1]) * int(images.stain.shape[-2])
        pair = pixels * SEARCH.bytes_per_pair_pixel
        rooms = iter([4 * pair, 2 * pair, 2 * pair, 2 * pair])
        with (
            mock.patch.object(search, "fit_bytes", lambda device: next(rooms)),
            mock.patch.object(search, "_descend", wraps=vars(search)["_descend"]) as descend,
        ):
            fits = stackfit.fit_at_planes(
                sections,
                images,
                sampler,
                positions_mm=[0.1, 0.15, 0.2],
                settings=replace(SEARCH, iterations=5),
            )
        sizes = [int(call.args[0].held.shape[0]) for call in descend.call_args_list]
        assert sizes == [9, 1, 4, 2, 2, 1]
        assert np.isfinite(fits.loss).all()


@pytest.mark.slow
def test_one_depth_with_several_pitches_is_one_candidate_per_pitch() -> None:
    with slab_job(positions=POSITIONS) as job:
        sections = job.sections
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        fits = stackfit.fit_at_planes(
            sections,
            images,
            sampler,
            positions_mm=0.15,
            pitch_deg=[-2.0, 0.0, 2.0],
            settings=replace(SEARCH, iterations=5),
        )
        assert fits.loss.shape == (3, 3)
        assert np.allclose(fits.positions_mm, 0.15)
        assert np.allclose(fits.pitch_deg, [[-2.0, 0.0, 2.0]] * 3)
        assert np.allclose(fits.yaw_deg, 0.0)
        assert fits.affine.shape == (3, 3, 2, 3) and np.isfinite(fits.affine).all()
        yawed = stackfit.fit_at_planes(
            sections,
            images,
            sampler,
            positions_mm=[0.1, 0.15],
            yaw_deg=3.0,
            settings=replace(SEARCH, iterations=5),
        )
        assert yawed.loss.shape == (3, 2)
        assert np.allclose(yawed.positions_mm, [[0.1, 0.15]] * 3)
        assert np.allclose(yawed.yaw_deg, 3.0) and np.allclose(yawed.pitch_deg, 0.0)


def test_the_pooled_paths_weigh_a_broad_valley_over_a_sharp_minimum() -> None:
    positions = np.arange(7.0)
    sharp = np.ones((3, 7))
    broad = np.ones((3, 7))
    for i in range(3):
        sharp[i, 2 * i + 1] = 0.0
        broad[i, 2 * i : 2 * i + 3] = 0.03
    options: dict[str, Any] = {"spacing_mm": 1.0, "spacing_weight": 0.0}
    hard = [stackfit.ordered_pool(cost, positions, tau=0.0, **options) for cost in (sharp, broad)]
    soft = [stackfit.ordered_pool(cost, positions, tau=0.2, **options) for cost in (sharp, broad)]
    assert hard[0].free_energy < hard[1].free_energy
    assert soft[1].free_energy < soft[0].free_energy
    for pooled, cost in zip(soft, (sharp, broad), strict=True):
        assert np.allclose(pooled.marginals.sum(axis=1), 1.0)
        choice = stackfit.ordered_choice(cost, positions, **options)
        assert pooled.free_energy <= stackfit.ordered_cost(cost, positions, choice, **options)
    assert np.allclose(hard[0].expected_mm, [1.0, 3.0, 5.0])
    assert (soft[1].spread_mm > 0).all() and np.allclose(hard[1].spread_mm, 0.0)
    near_zero = stackfit.ordered_pool(sharp, positions, tau=1e-4, **options)
    assert np.isclose(near_zero.free_energy, hard[0].free_energy, atol=1e-3)


@pytest.mark.slow
def test_a_depth_search_reports_its_close_sizes_and_keeps_every_choice() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        sections = sorted(job.sections, key=lambda s: s.position_mm)
        sampler = job.atlas.sampler(images=("template",), device="cpu")
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        search = stackfit.DepthSearchSettings(
            scales=(0.98, 1.0, 1.02),
            extend=0,
            coarse_um=None,
            tie_per_section=1.0,
            tie_z=1e9,
            pool_tau=0.01,
        )
        found = stackfit.search_depths(
            sections,
            images,
            sampler,
            positions_mm=[0.0, 0.1, 0.2, 0.25],
            settings=replace(SEARCH, iterations=20),
            search=search,
        )
        assert len(found.choices) == len(found.scales)
        assert found.choice.tolist() == found.choices[found.scales.index(found.scale)].tolist()
        assert {tie.label for tie in found.ties} == set(found.scales) - {found.scale}
        assert all(tie.extra >= 0 for tie in found.ties)


@pytest.mark.slow
def test_a_held_start_keeps_where_the_section_lies_and_a_brain_start_recentres() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        section = job.section("s1.png")
        moved = section.fixed_to_moving.copy()
        moved[:, 2] += [25.0, -15.0]
        assert job.write([section.transform_from(moved)]).ok
        sections = [job.section("s1.png")]
        sampler = job.atlas.sampler(device="cpu", images=("template",))
        images = stackfit.StackImages.read(sections, um_per_px=50.0)
        tissue = images.tissue[0, 0].numpy()
        fit_xy = images.fit_xy[0].numpy()
        centre = (tissue[..., None] * fit_xy).sum(axis=(0, 1)) / tissue.sum()
        lies = moved[:, :2] @ centre + moved[:, 2]
        found = {}
        for start in ("held", "brain"):
            fits = stackfit.fit_at_planes(
                sections,
                images,
                sampler,
                positions_mm=[sections[0].position_mm],
                settings=replace(SEARCH, iterations=0, start_from=start),
            )
            matrix = fits.affine[0, 0]
            found[start] = matrix[:, :2] @ centre + matrix[:, 2]
        assert np.abs(found["held"] - lies).max() < 0.5
        assert np.abs(found["brain"] - lies).max() > 5.0


def test_the_default_metric_leaves_a_sections_marked_damage_out() -> None:
    """Where a section's marked damage lies, read with ``damage`` (the default), the atlas may
    read anything: the default metric does not change; read with ``damage=False`` it does. The
    change lies further inside the damage than the metric's blurs reach."""
    from langslice.core.atlas.sampler import AtlasSample
    from langslice.engines.stackfit.search import PairImages, default_metric

    name = next(iter(POSITIONS))
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [name])
        job.mark_damage(job.section(name), ["CTX:left"])
        section = job.section(name)

        def loss(images: Any, template: torch.Tensor) -> float:
            pairs = PairImages(
                stain=images.stain,
                tissue=images.tissue,
                background=images.background,
                valid=images.valid,
                masked=images.masked,
            )
            return float(
                default_metric(
                    AtlasSample({"template": template}, torch.ones_like(template)), pairs
                )[0]
            )

        kept = stackfit.StackImages.read([section], um_per_px=50.0)
        plain = stackfit.StackImages.read([section], um_per_px=50.0, damage=False)
        left_out = (kept.tissue[0, 0] < 0.5) & (plain.tissue[0, 0] >= 0.5)
        deep = torch.as_tensor(ndimage.binary_erosion(left_out.numpy(), iterations=12))
        assert deep.any()
        template = torch.rand((1, *deep.shape), generator=torch.Generator().manual_seed(0))
        changed = template.clone()
        changed[0][deep] = 5.0
        assert loss(kept, template) == pytest.approx(loss(kept, changed), abs=1e-6)
        assert abs(loss(plain, template) - loss(plain, changed)) > 0.01
