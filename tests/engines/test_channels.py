"""Pairs of images a fit compares besides its first (``register``'s
*channels*): how a call names them, what a method of the caller's sees of
them, and that FireANTs and Elastix fit on them where the first pair holds
nothing to fit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.geometry.image import Image
from langslice.core.geometry.registration import (
    FixedGrid,
    RegistrationResult,
    after_initial,
    on_fixed_grid,
)
from langslice.core.geometry.transforms import AffineTransform
from langslice.core.refusal import RefusedError
from langslice.engines.channels import Channel, channels_of
from tests.registration_calls import elastix, stain
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"
BUMP = (90, 96)


def test_a_channel_is_a_pair_a_triple_a_dict_or_a_channel() -> None:
    assert channels_of(None) == ()
    assert channels_of([]) == ()
    assert channels_of([("tissue", "brain")]) == (Channel("tissue", "brain"),)
    assert channels_of([("tissue", "brain", 2)]) == (Channel("tissue", "brain", 2.0),)
    given = {"section_image": "a", "atlas_image": "b", "weight": 0.5, "metric": "mean_squares"}
    assert channels_of([given, Channel("c", "d")]) == (
        Channel("a", "b", 0.5, "mean_squares"),
        Channel("c", "d"),
    )
    assert channels_of([{**given, "normalize": False}]) == (
        Channel("a", "b", 0.5, "mean_squares", normalize=False),
    )


FORM = "channels is a list"


@pytest.mark.parametrize(
    ("given", "words"),
    [
        ("tissue", FORM),
        (("tissue", "brain"), FORM),
        ([("tissue",)], FORM),
        ([("tissue", "brain", 1.0, "mean_squares")], FORM),
        ([{"section_image": "tissue"}], FORM),
        ([{"section_image": "tissue", "atlas_image": "brain", "weights": 1.0}], FORM),
        ([("tissue", "brain", 0.0)], "weight is above 0"),
        ([("tissue", "brain", float("nan"))], "weight is above 0"),
        (
            [{"section_image": "tissue", "atlas_image": "brain", "metric": "dice"}],
            "metric is one of",
        ),
        ([("", "brain")], "a channel names both images"),
    ],
)
def test_another_form_of_channels_is_refused(given: Any, words: str) -> None:
    with pytest.raises(RefusedError, match=words):
        channels_of(given)


def _flat_pair(job: Any) -> None:
    section = job.section(SECTION)
    rows, cols = np.asarray(section.raster(raw=True, oriented=False).array).shape[:2]
    job.add_image(SECTION, "flat", np.full((rows, cols), 128, np.uint8))
    job.atlas.add_image("flat", regions={"root": 0.5})


class Still:
    """A method of the test's own that records what it is handed and moves nothing."""

    def __init__(self) -> None:
        self.seen: list[tuple[FixedGrid, Any, Any]] = []

    def register(
        self,
        fixed: Image,
        moving: Image,
        *,
        initial_transform: Any = None,
        fixed_mask: Any = None,
        moving_mask: Any = None,
        metric: Any = None,
        regularizer: Any = None,
        weights: Any = None,
    ) -> RegistrationResult:
        grid = on_fixed_grid(
            fixed,
            moving,
            initial_transform=initial_transform,
            fixed_mask=fixed_mask,
            moving_mask=moving_mask,
            weights=weights,
        )
        self.seen.append((grid, metric, weights))
        return RegistrationResult(
            after_initial(initial_transform, AffineTransform.identity(2)), "Still"
        )


@pytest.mark.slow
def test_a_method_sees_each_channel_prepared_as_the_first_pair_and_an_unknown_image_fails() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        section = job.section(SECTION)
        still = Still()
        prepared = (stain(section, edges=False),)
        made = engines.register(
            section, still, preprocess=prepared, channels=[("preprocessed", "nissl", 2)]
        )
        assert len(made) == 1 and not made.failed
        grid, metric, weights = still.seen[0]
        assert grid.channels == 2
        assert np.array_equal(grid.fixed[..., 1], grid.fixed[..., 0])
        assert np.array_equal(grid.moving[..., 1], grid.moving[..., 0])
        assert tuple(weights) == (1.0, 2.0) and tuple(metric) == (None, None)
        record = made[0].transform.fit if made[0].transform is not None else None
        assert record is not None and record["channels"] == [
            {
                "section_image": "preprocessed",
                "atlas_image": "nissl",
                "weight": 2.0,
                "metric": None,
                "normalize": True,
            }
        ]
        together = engines.register(
            [job.section(name) for name in POSITIONS], Still(), preprocess=prepared, at_once=3
        )
        assert len(together) == 3 and not together.failed, together.failed
        rows, cols = np.asarray(section.raster(raw=True, oriented=False).array).shape[:2]
        half = np.zeros((rows, cols), np.float32)
        half[:, : cols // 2] = 1.0
        job.add_image(SECTION, "half", half)
        job.atlas.add_image("painted", regions={"root": 0.5})
        own = {"section_image": "half", "atlas_image": "painted", "normalize": False}
        still = Still()
        engines.register(
            section, still, preprocess=prepared, channels=[own, {**own, "normalize": True}]
        )
        grid = still.seen[0][0]
        kept, stretched = grid.fixed[..., 1], grid.moving[..., 1]
        brain = np.asarray(grid.moving_mask)
        assert set(np.unique(np.round(kept, 3))) <= {0.0, 1.0}
        assert np.median(stretched[brain]) == pytest.approx(0.5, abs=0.01)
        assert stretched.max() <= 0.51
        assert grid.moving[..., 2][brain].max() > 0.9
        unknown = engines.register(section, Still(), channels=[("nope", "nissl")])
        assert not unknown and len(unknown.failed) == 1


@pytest.mark.slow
def test_elastix_and_fireants_fit_a_channel_where_the_first_pair_is_flat() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        _flat_pair(job)
        section = job.section(SECTION)
        native = section.native_xy()
        flat: dict[str, Any] = {"fixed": "flat", "moving": "flat"}
        pair = [("preprocessed", "nissl")]
        bspline = engines.ElastixBSplineRegistration(parameters={"MaximumNumberOfIterations": 20})
        coarse = (stain(section, edges=False, spacing_um=40.0),)

        alone = engines.register(section, bspline, preprocess=coarse, **flat)
        paired = engines.register(section, bspline, preprocess=coarse, channels=pair, **flat)
        assert not alone.failed and not paired.failed, (alone.failed, paired.failed)
        assert np.allclose((alone[0].map - native)[BUMP], 0.0, atol=0.05)
        assert (paired[0].map - native)[BUMP] == pytest.approx([1.8, 0.6], abs=0.5)
        deformation = paired[0].deformation
        assert deformation is not None
        step = deformation.steps[0]["settings"]
        assert step["channels"] == [
            {
                "section_image": "preprocessed",
                "atlas_image": "nissl",
                "weight": 1.0,
                "metric": None,
                "normalize": True,
            }
        ]

        syn = engines.FireantsSyNRegistration(iterations=(80, 50, 25))
        edged = (stain(section, spacing_um=40.0),)
        alone = engines.register(section, syn, preprocess=edged, **flat)
        paired = engines.register(section, syn, preprocess=edged, channels=pair, **flat)
        assert not alone.failed and not paired.failed, (alone.failed, paired.failed)
        assert np.allclose((alone[0].map - native)[BUMP], 0.0, atol=0.05)
        assert (paired[0].map - native)[BUMP][0] > 0.3


@pytest.mark.slow
def test_the_elastix_affine_fits_a_channel_by_its_own_metric_where_the_first_pair_is_flat() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        _flat_pair(job)
        section = job.section(SECTION)
        moved = section.fixed_to_moving.copy()
        moved[:, 2] += [3.0, 0.0]
        flat: dict[str, Any] = {
            "fixed": "flat",
            "moving": "flat",
            "edges": False,
            "initial_transform": moved,
        }
        pair = {"section_image": "preprocessed", "atlas_image": "nissl", "weight": 0.5}

        def shift(**options: Any) -> np.ndarray:
            made = elastix(section, **flat, **options)
            assert len(made) == 1 and not made.failed, made.failed
            return made[0].matrix[:, 2] - section.fixed_to_moving[:, 2]

        assert shift() == pytest.approx([3.0, 0.0], abs=0.05)
        assert shift(channels=[pair]) == pytest.approx([0.0, 0.0], abs=0.3)
        squares = elastix(section, **flat, channels=[{**pair, "metric": "mean_squares"}])
        transform = squares[0].transform
        assert transform is not None
        fit = transform.fit
        assert fit is not None
        assert fit["channels"] == [{**pair, "metric": "mean_squares", "normalize": True}]
        assert fit["parameters"]["metrics"][1] == "AdvancedMeanSquares"
        assert not np.allclose(
            squares[0].matrix[:, 2] - section.fixed_to_moving[:, 2], 0.0, atol=0.3
        )


def test_a_channel_takes_what_fixed_and_moving_take() -> None:
    """A channel's images as arrays, ``Image`` s, a dict by section id or a callable, as
    ``fixed`` and ``moving`` take them; a side of several layers is refused."""
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        painted = np.zeros((height, width), np.float32)
        painted[:, : width // 2] = 1.0
        plane = job.atlas.reslice(section.slice_plane, "nissl")
        still = Still()
        made = engines.register(
            section,
            still,
            channels=[
                (painted, plane),
                {"section_image": {SECTION: painted}, "atlas_image": lambda s, p: plane},
            ],
        )
        assert len(made) == 1 and not made.failed, made.failed
        grid = still.seen[0][0]
        assert grid.channels == 3
        assert np.array_equal(grid.fixed[..., 1], painted)
        assert np.array_equal(grid.fixed[..., 2], painted)
        assert np.array_equal(grid.moving[..., 1], grid.moving[..., 0])
        record = made[0].transform.fit if made[0].transform is not None else None
        assert record is not None
        assert [c["section_image"] for c in record["channels"]] == ["ndarray", "dict"]
        assert [c["atlas_image"] for c in record["channels"]] == ["Image", "<lambda>"]
        layered = engines.register(
            section, Still(), channels=[(np.stack([painted, painted], -1), "nissl")]
        )
        assert not layered and len(layered.failed) == 1
        refusal = layered.failed[0].refusal
        assert "channel of its own" in refusal.message
