"""Three measures of how alike two samplings are: ``langslice.similarity``.

:func:`mutual_information` (two images of different contrast),
:func:`correlation_ratio` (how well regions explain an image's brightness)
and :func:`overlap` (two masks). Each is a pure measure over the trailing
sample axes, batched over the leading ones, on numpy arrays or torch tensors
(a tensor in gives a tensor out, on its device, with gradients). None of them
searches, chooses or weighs anything.

They rank candidates to look at and never choose a fit: on histology against
an MRI-like template they often prefer a wrong placement (on a rat brain,
mutual information chose planes 0.3 to 1 mm from the ones its authors
placed), so the picture of a candidate decides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Numerics:
    """The small numbers the measures guard their divisions and logarithms
    with: ``span`` under a value range, ``mass`` under a sum of weights and
    ``log`` inside a logarithm."""

    span: float = 1e-12
    mass: float = 1e-12
    log: float = 1e-12


NUMERICS = Numerics()
BINS = 32


@dataclass(frozen=True)
class _Backend:
    """The array library the inputs of one call live in: numpy, or torch when
    any of them is a tensor (then every input is made a tensor on that
    tensor's device)."""

    xp: Any
    like: Any = None

    @property
    def is_torch(self) -> bool:
        return self.like is not None

    def array(self, value: Any) -> Any:
        """*value* as a floating array of this library."""
        if not self.is_torch:
            return np.asarray(value, dtype=np.float64)
        held = self.xp.as_tensor(value, device=self.like.device)
        return held if held.is_floating_point() else held.to(self.xp.float32)

    def integers(self, value: Any) -> Any:
        """*value* as 64-bit integers of this library."""
        if not self.is_torch:
            return np.asarray(value).astype(np.int64)
        return self.xp.as_tensor(value, device=self.like.device).to(self.xp.int64)

    def labelled(self, groups: Any) -> bool:
        """Whether *groups* holds labels (integers or booleans) and not how
        much of each sample each group covers (floats)."""
        if self.is_torch:
            return not self.xp.as_tensor(groups).is_floating_point()
        return np.asarray(groups).dtype.kind in "iub"

    def broadcast(self, *values: Any) -> list[Any]:
        if self.is_torch:
            return list(self.xp.broadcast_tensors(*values))
        return [np.asarray(held) for held in np.broadcast_arrays(*values)]

    def scatter(self, index: Any, weights: Any, size: int) -> Any:
        """The sum of *weights* at each of *size* slots named by *index*."""
        if self.is_torch:
            empty = self.xp.zeros(size, dtype=weights.dtype, device=weights.device)
            return empty.index_add(0, index.reshape(-1), weights.reshape(-1))
        return np.bincount(index.reshape(-1), weights=weights.reshape(-1), minlength=size)

    def rows(self, count: int, like: Any) -> Any:
        """``0 .. count - 1`` as a column, to number the batch's rows."""
        if self.is_torch:
            return self.xp.arange(count, device=like.device).reshape(-1, 1)
        return np.arange(count).reshape(-1, 1)


def _backend(*values: Any) -> _Backend:
    for value in values:
        if type(value).__module__.split(".")[0] == "torch":
            import torch

            return _Backend(torch, value)
    return _Backend(np)


def _flat(lib: _Backend, values: list[Any], sample_dims: int) -> tuple[list[Any], tuple[int, ...]]:
    """*values* broadcast against each other and flattened to ``(rows,
    samples)``, with the batch shape the rows stand for."""
    spread = lib.broadcast(*values)
    shape = tuple(int(n) for n in spread[0].shape)
    if sample_dims < 1 or sample_dims > len(shape):
        raise ValueError(
            f"sample_dims is 1 to {len(shape)} for inputs of shape {shape}; got {sample_dims}"
        )
    batch = shape[: len(shape) - sample_dims]
    return [held.reshape(int(np.prod(batch, dtype=np.int64)), -1) for held in spread], batch


def _weights(lib: _Backend, mask: Any, like: Any) -> Any:
    """*mask* as weights (True or a number above 0 counts; None counts every
    sample)."""
    if mask is None:
        return lib.xp.ones_like(like)
    return lib.array(mask) * lib.xp.ones_like(like)


def _binned(lib: _Backend, values: Any, weights: Any, bins: int) -> tuple[Any, Any]:
    """Each row of *values* on ``0 .. bins - 1`` over the range of its
    weighted samples: the bin below each value and how far it is toward the
    next (a value shares its weight between the two)."""
    xp = lib.xp
    counted = weights > 0
    low = xp.amin(xp.where(counted, values, xp.amax(values)), -1)[:, None]
    high = xp.amax(xp.where(counted, values, xp.amin(values)), -1)[:, None]
    placed = xp.clip((values - low) / (high - low + NUMERICS.span) * (bins - 1), 0, bins - 1)
    below = xp.clip(xp.floor(placed), 0, bins - 2)
    return lib.integers(below), placed - below


def mutual_information(
    a: Any, b: Any, *, mask: Any = None, bins: int = BINS, sample_dims: int = 2
) -> Any:
    """The mutual information of *a* and *b*, in nats: how much knowing one
    image's brightness at a point says about the other's, whatever the
    relation between them (a stain against a template of another contrast).

    Parameters
    ----------
    a, b
        The two samplings, broadcast against each other: ``(..., *samples)``.
        Each is spread over its own range, so a brightness scale or offset
        changes nothing.
    mask
        Which samples count, broadcast the same way: True or a weight above
        0; None for all.
    bins
        The bins of each image's brightness, at least 2. A value shares its
        weight between the two nearest, which is what makes the measure
        differentiable.
    sample_dims
        How many trailing axes are the samples: 2 for images, 1 for a list
        of points.

    Returns
    -------
    array or tensor
        One number per leading index, ``(...)``; 0 for independent images,
        larger for more alike. Torch tensors in give a tensor with gradients.
    """
    if bins < 2:
        raise ValueError(f"bins is at least 2; got {bins}")
    lib = _backend(a, b, mask)
    xp = lib.xp
    first, second = lib.array(a), lib.array(b)
    (first, second, weights), batch = _flat(
        lib, [first, second, _weights(lib, mask, first * second)], sample_dims
    )
    low_a, toward_a = _binned(lib, first, weights, bins)
    low_b, toward_b = _binned(lib, second, weights, bins)
    count = int(first.shape[0])
    row = lib.rows(count, first) * (bins * bins)
    joint = 0.0
    for step_a, share_a in ((0, 1.0 - toward_a), (1, toward_a)):
        for step_b, share_b in ((0, 1.0 - toward_b), (1, toward_b)):
            slot = row + (low_a + step_a) * bins + (low_b + step_b)
            joint = joint + lib.scatter(slot, weights * share_a * share_b, count * bins * bins)
    joint = joint.reshape(count, bins, bins)
    joint = joint / (joint.sum((1, 2))[:, None, None] + NUMERICS.mass)
    apart = joint.sum(2)[:, :, None] * joint.sum(1)[:, None, :]
    gained = joint * (xp.log(joint + NUMERICS.log) - xp.log(apart + NUMERICS.log))
    return gained.sum((1, 2)).reshape(batch)


def correlation_ratio(values: Any, groups: Any, *, mask: Any = None, sample_dims: int = 2) -> Any:
    """The correlation ratio of *values* given *groups*: the share of the
    values' variance that the groups' means explain, from 0 (the groups say
    nothing about the brightness) to 1 (each group has one brightness).

    Parameters
    ----------
    values
        The brightness, ``(..., *samples)``.
    groups
        Which group each sample is in. Integers (region ids, any numbers):
        labels, broadcast against *values*. Floats: how much of each sample
        each of ``R`` groups covers, ``(..., R, *samples)``, the form
        ``planes.sample(regions)`` gives; a sample no group covers is left
        out.
    mask
        Which samples count, broadcast against *values*: True or a weight
        above 0; None for all.
    sample_dims
        How many trailing axes are the samples: 2 for images, 1 for a list
        of points.

    Returns
    -------
    array or tensor
        One number per leading index, ``(...)``. Torch tensors in give a
        tensor with gradients in *values* and in a float *groups*.
    """
    lib = _backend(values, groups, mask)
    xp = lib.xp
    seen = lib.array(values)
    if lib.labelled(groups):
        (seen, weights, named), batch = _flat(
            lib, [seen, _weights(lib, mask, seen), lib.array(groups)], sample_dims
        )
        _distinct, member = xp.unique(lib.integers(named), return_inverse=True)
        member = member.reshape(seen.shape)
        kinds = int(member.max()) + 1 if int(seen.shape[1]) else 1
        count = int(seen.shape[0])
        slot = lib.rows(count, seen) * kinds + member
        mass = lib.scatter(slot, weights, count * kinds).reshape(count, kinds)
        total = lib.scatter(slot, weights * seen, count * kinds).reshape(count, kinds)
        whole = weights
    else:
        covered = lib.array(groups)
        seen_each = seen[(..., None, *([slice(None)] * sample_dims))]
        each_weight = _weights(lib, mask, seen)[(..., None, *([slice(None)] * sample_dims))]
        (spread, share), group_batch = _flat(lib, [seen_each, covered * each_weight], sample_dims)
        batch, kinds = group_batch[:-1], group_batch[-1]
        count = int(np.prod(batch, dtype=np.int64))
        share = share.reshape(count, kinds, -1)
        spread = spread.reshape(count, kinds, -1)
        mass = share.sum(2)
        total = (share * spread).sum(2)
        whole = share.sum(1)
        seen = spread[:, 0, :]
    everything = whole.sum(1)[:, None] + NUMERICS.mass
    mean = (whole * seen).sum(1)[:, None] / everything
    spread_all = (whole * (seen - mean) ** 2).sum(1)
    means = total / (mass + NUMERICS.mass)
    between = (mass * (means - mean) ** 2).sum(1)
    return (between / (spread_all + NUMERICS.span)).reshape(batch)


def overlap(a: Any, b: Any, *, mask: Any = None, sample_dims: int = 2) -> Any:
    """The Dice overlap of two masks: twice what they share over what they
    hold together, 0 for masks that never meet and 1 for the same mask.

    Parameters
    ----------
    a, b
        The two masks, broadcast against each other, ``(..., *samples)``:
        booleans, or how much of each sample is covered, 0 to 1.
    mask
        Which samples count, broadcast the same way: True or a weight above
        0; None for all.
    sample_dims
        How many trailing axes are the samples: 2 for images, 1 for a list
        of points.

    Returns
    -------
    array or tensor
        One number per leading index, ``(...)``; 0 where both masks are
        empty. Torch tensors in give a tensor with gradients.
    """
    lib = _backend(a, b, mask)
    first, second = lib.array(a), lib.array(b)
    (first, second, weights), batch = _flat(
        lib, [first, second, _weights(lib, mask, first * second)], sample_dims
    )
    shared = (weights * first * second).sum(1)
    held = (weights * (first + second)).sum(1)
    return (2.0 * shared / (held + NUMERICS.mass)).reshape(batch)
