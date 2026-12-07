"""The similarity measures a script ranks candidates with.

Each is checked on cases whose answer is known, on numpy and on torch alike,
over batches and under a mask, and torch gradients flow through each.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from langslice import similarity

RNG = np.random.default_rng(7)
SHAPE = (48, 64)
IMAGE = RNG.random(SHAPE)
NOISE = RNG.random(SHAPE)
LABELS = (np.arange(SHAPE[1]) // 16)[None, :].repeat(SHAPE[0], axis=0)


def test_mutual_information_is_high_for_a_remapped_image_and_near_zero_for_noise() -> None:
    same = float(similarity.mutual_information(IMAGE, IMAGE))
    assert same > 2.0
    assert float(similarity.mutual_information(IMAGE, 3.0 * IMAGE + 2.0)) == pytest.approx(same)
    inverted = float(similarity.mutual_information(IMAGE, -IMAGE))
    assert inverted == pytest.approx(same, rel=0.05)
    assert float(similarity.mutual_information(IMAGE, NOISE)) < 0.25
    assert float(similarity.mutual_information(IMAGE, np.zeros(SHAPE))) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="bins"):
        similarity.mutual_information(IMAGE, IMAGE, bins=1)


def test_the_measures_run_over_leading_axes_and_leave_masked_samples_out() -> None:
    candidates = np.stack([NOISE, IMAGE**2, IMAGE[::-1]])
    scores = similarity.mutual_information(IMAGE, candidates)
    assert scores.shape == (3,) and int(np.argmax(scores)) == 1
    points = similarity.mutual_information(IMAGE.ravel(), candidates.reshape(3, -1), sample_dims=1)
    assert np.allclose(points, scores)
    spoiled = candidates.copy()
    spoiled[:, :, 32:] = RNG.random((3, SHAPE[0], 32))
    keep = np.zeros(SHAPE, dtype=bool)
    keep[:, :32] = True
    masked = similarity.mutual_information(IMAGE, spoiled, mask=keep)
    assert np.allclose(masked, similarity.mutual_information(IMAGE[:, :32], candidates[:, :, :32]))
    with pytest.raises(ValueError, match="sample_dims"):
        similarity.mutual_information(IMAGE, IMAGE, sample_dims=3)


def test_the_correlation_ratio_is_the_variance_the_groups_explain() -> None:
    flat = LABELS * 10.0
    assert float(similarity.correlation_ratio(flat, LABELS)) == pytest.approx(1.0)
    assert float(similarity.correlation_ratio(NOISE, LABELS)) < 0.02
    mixed = flat + 10.0 * (NOISE - 0.5)
    within = np.mean([mixed[LABELS == g].var() for g in range(4)])
    expected = 1.0 - within / mixed.var()
    assert float(similarity.correlation_ratio(mixed, LABELS)) == pytest.approx(expected, abs=1e-9)
    covered = np.stack([(LABELS == g).astype(float) for g in range(4)])
    assert float(similarity.correlation_ratio(mixed, covered)) == pytest.approx(expected, abs=1e-9)
    stacked = similarity.correlation_ratio(np.stack([flat, NOISE]), LABELS)
    assert stacked.shape == (2,) and stacked[0] > 0.99 > 0.02 > stacked[1]
    half = LABELS < 2
    partly = similarity.correlation_ratio(mixed, covered, mask=half)
    assert float(partly) == pytest.approx(
        float(similarity.correlation_ratio(mixed[:, :32], LABELS[:, :32])), abs=1e-9
    )


def test_overlap_is_the_dice_of_two_masks() -> None:
    left = np.zeros(SHAPE, dtype=bool)
    left[:, :32] = True
    middle = np.zeros(SHAPE, dtype=bool)
    middle[:, 16:48] = True
    assert float(similarity.overlap(left, left)) == pytest.approx(1.0)
    assert float(similarity.overlap(left, ~left)) == 0.0
    assert float(similarity.overlap(left, middle)) == pytest.approx(0.5)
    assert float(similarity.overlap(np.zeros(SHAPE), np.zeros(SHAPE))) == 0.0
    both = similarity.overlap(left, np.stack([left, middle, ~left]))
    assert np.allclose(both, [1.0, 0.5, 0.0])
    assert float(similarity.overlap(left, middle, mask=left)) == pytest.approx(2 / 3)
    assert float(similarity.overlap(0.5 * left, left)) == pytest.approx(2 / 3)


def test_numpy_and_torch_agree_and_torch_gradients_flow() -> None:
    candidates = np.stack([NOISE, IMAGE**2])
    covered = np.stack([(LABELS == g).astype(float) for g in range(4)])
    keep = LABELS < 3
    image = torch.tensor(IMAGE, requires_grad=True)
    moving = torch.tensor(candidates, requires_grad=True)
    soft = torch.tensor(covered, requires_grad=True)
    information = similarity.mutual_information(image, moving, mask=torch.tensor(keep))
    ratio = similarity.correlation_ratio(moving, soft, mask=keep)
    by_label = similarity.correlation_ratio(moving, torch.tensor(LABELS))
    dice = similarity.overlap(soft, moving[:, None])
    assert isinstance(information, torch.Tensor) and information.shape == (2,)
    assert np.allclose(
        information.detach().numpy(),
        similarity.mutual_information(IMAGE, candidates, mask=keep),
        atol=1e-9,
    )
    assert np.allclose(
        ratio.detach().numpy(), similarity.correlation_ratio(candidates, covered, mask=keep)
    )
    assert np.allclose(
        by_label.detach().numpy(), similarity.correlation_ratio(candidates, LABELS), atol=1e-9
    )
    assert dice.shape == (2, 4)
    assert np.allclose(dice.detach().numpy(), similarity.overlap(covered, candidates[:, None]))
    (information.sum() + ratio.sum() + by_label.sum() + dice.sum()).backward()
    for leaf in (image, moving, soft):
        assert leaf.grad is not None and torch.isfinite(leaf.grad).all()
        assert float(leaf.grad.abs().sum()) > 0.0
    single = similarity.mutual_information(torch.tensor(IMAGE, dtype=torch.float32), IMAGE)
    assert isinstance(single, torch.Tensor) and single.shape == ()
