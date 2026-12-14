"""Pairs of images a fit compares besides its first (*channels*): how a call
names them, what a solver of the caller's sees of them, and that FireANTs and
Elastix fit on them where the first pair holds nothing to fit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from langslice import engines
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.engines import FitPair
from langslice.engines._shared.channels import Channel, channels_of
from tests.synthetic_job import POSITIONS, fit_affine, synthetic_job

SECTION = "s0.png"
BUMP = (96, 104)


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


@pytest.mark.parametrize(
    "given",
    [
        "tissue",
        ("tissue", "brain"),
        [("tissue",)],
        [("tissue", "brain", 1.0, "mean_squares")],
        [{"section_image": "tissue"}],
        [{"section_image": "tissue", "atlas_image": "brain", "weights": 1.0}],
        [("tissue", "brain", 0.0)],
        [("tissue", "brain", float("nan"))],
        [{"section_image": "tissue", "atlas_image": "brain", "metric": "dice"}],
        [("", "brain")],
    ],
)
def test_another_form_of_channels_is_refused(given: Any) -> None:
    with pytest.raises(RefusedError) as refused:
        channels_of(given)
    assert refused.value.code == RefusalCode.BAD_ARGUMENT


def _flat_pair(job: Any) -> None:
    section = job.section(SECTION)
    rows, cols = np.asarray(section.raster(raw=True, oriented=False).array).shape[:2]
    job.context.writes.add_image(SECTION, "flat", np.full((rows, cols), 128, np.uint8))
    job.atlas.add_image("flat", regions={"root": 0.5})


@pytest.mark.slow
def test_a_solver_sees_each_channel_prepared_as_the_first_pair_and_an_unknown_image_fails() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, list(POSITIONS))
        section = job.section(SECTION)
        seen: list[FitPair] = []

        def still(pair: FitPair) -> np.ndarray:
            seen.append(pair)
            return np.zeros((*pair.fixed.shape, 2), dtype=np.float32)

        made = engines.custom(
            section, still, detail="coarse", channels=[("preprocessed", "nissl", 2)]
        )
        assert len(made) == 1 and not made.failed
        (channel,) = seen[0].channels
        assert np.array_equal(channel.fixed, seen[0].fixed)
        assert np.array_equal(channel.moving, seen[0].moving)
        assert (channel.section_image, channel.weight, channel.metric) == (
            "preprocessed",
            2.0,
            None,
        )
        together = engines.custom(
            [job.section(name) for name in POSITIONS], still, detail="coarse", at_once=3
        )
        assert len(together) == 3 and not together.failed, together.failed
        rows, cols = np.asarray(section.raster(raw=True, oriented=False).array).shape[:2]
        half = np.zeros((rows, cols), np.float32)
        half[:, : cols // 2] = 1.0
        job.context.writes.add_image(SECTION, "half", half)
        job.atlas.add_image("painted", regions={"root": 0.5})
        own = {"section_image": "half", "atlas_image": "painted", "normalize": False}
        seen.clear()
        engines.custom(section, still, detail="coarse", channels=[own, {**own, "normalize": True}])
        kept, stretched = seen[0].channels
        brain = seen[0].moving_mask
        assert set(np.unique(np.round(kept.fixed, 3))) <= {0.0, 1.0}
        assert np.median(kept.moving[brain]) == pytest.approx(0.5, abs=0.01)
        assert kept.moving.max() <= 0.51
        assert stretched.moving[brain].max() > 0.9
        unknown = engines.custom(section, still, detail="coarse", channels=[("nope", "nissl")])
        assert not unknown and len(unknown.failed) == 1
        assert unknown.failed[0].refusal.code == RefusalCode.NOT_FOUND


@pytest.mark.slow
def test_elastix_and_fireants_fit_a_channel_where_the_first_pair_is_flat() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        _flat_pair(job)
        section = job.section(SECTION)
        native = section.frame().native_xy()
        flat: dict[str, Any] = {"section_image": "flat", "atlas_image": "flat", "detail": "coarse"}
        stain = [("preprocessed", "nissl")]
        iterations = {"MaximumNumberOfIterations": 20}

        alone = engines.elastix_warp(section, parameters=iterations, **flat)
        paired = engines.elastix_warp(section, parameters=iterations, channels=stain, **flat)
        assert not alone.failed and not paired.failed, (alone.failed, paired.failed)
        assert np.allclose((alone[0].map - native)[BUMP], 0.0, atol=0.05)
        assert (paired[0].map - native)[BUMP] == pytest.approx([1.8, 0.6], abs=0.5)
        deformation = paired[0].deformation
        assert deformation is not None
        step = deformation["steps"][0]["settings"]
        assert step["channels"] == [
            {
                "section_image": "preprocessed",
                "atlas_image": "nissl",
                "weight": 1.0,
                "metric": None,
                "normalize": True,
            }
        ]

        alone = engines.fireants(section, **flat)
        paired = engines.fireants(section, channels=stain, **flat)
        assert not alone.failed and not paired.failed, (alone.failed, paired.failed)
        assert np.allclose((alone[0].map - native)[BUMP], 0.0, atol=0.05)
        assert (paired[0].map - native)[BUMP][0] > 0.3


@pytest.mark.slow
def test_the_elastix_affine_fits_a_channel_by_its_own_metric_where_the_first_pair_is_flat() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        _flat_pair(job)
        section = job.section(SECTION)
        moved = section.fit_to_native.copy()
        moved[:, 2] += [3.0, 0.0]
        flat: dict[str, Any] = {
            "section_image": "flat",
            "atlas_image": "flat",
            "edges": False,
            "start": moved,
        }
        stain = {"section_image": "preprocessed", "atlas_image": "nissl", "weight": 0.5}

        def shift(**options: Any) -> np.ndarray:
            made = engines.elastix(section, **flat, **options)
            assert len(made) == 1 and not made.failed, made.failed
            return made[0].matrix[:, 2] - section.fit_to_native[:, 2]

        assert shift() == pytest.approx([3.0, 0.0], abs=0.05)
        assert shift(channels=[stain]) == pytest.approx([0.0, 0.0], abs=0.3)
        squares = engines.elastix(section, **flat, channels=[{**stain, "metric": "mean_squares"}])
        transform = squares[0].transform
        assert transform is not None
        fit = transform.fit
        assert fit is not None
        held = {**stain, "metric": "mean_squares", "normalize": True}
        assert fit["channels"] == [held]
        assert fit["inputs"]["channels"] == [held]
        assert not np.allclose(squares[0].matrix[:, 2] - section.fit_to_native[:, 2], 0.0, atol=0.3)
