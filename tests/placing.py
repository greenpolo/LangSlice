"""In-plane transforms the tests write: a section's transform moved by affine parameters in plain
units, and six stored numbers as a registration."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from langslice.core.geometry.affine import (
    IDENTITY_PARAMS,
    denormalized_affine,
    normalized_affine,
    physical_affine_matrix,
)
from langslice.job.registration import Registration, params_registration


def from_params(section: Any, params: Sequence[float], **given: Any) -> Registration:
    """The six normalized numbers *params* ``[a, b, tx, c, d, ty]`` (what the job stores) as a
    registration of *section*'s in-plane transform, not written."""
    record = section.reach.records.get(section.id)
    return params_registration(section.reach, record, params, **given)


def adjusted(
    section: Any,
    *,
    shift_mm: Sequence[float] = (0.0, 0.0),
    rotate_deg: float = 0.0,
    scale: float | Sequence[float] = 1.0,
    shear: float = 0.0,
    initial_transform: str = "current",
    note: str = "",
) -> Registration:
    """*section*'s written transform (the identity with *initial_transform* ``"identity"`` or
    before it has one) moved by *shift_mm* right and down, *rotate_deg* counter-clockwise on
    screen, *scale* and *shear* about the section's centre, as a registration not written."""
    record = section.reach.records.get(section.id)
    if initial_transform == "identity" or record.transform is None:
        base = list(IDENTITY_PARAMS)
    else:
        base = [float(v) for v in record.transform.params]
    scales = (float(scale), float(scale)) if isinstance(scale, (int, float)) else tuple(scale)
    size = section.fixed_size
    moved_by = physical_affine_matrix(
        rotation_deg=float(rotate_deg),
        scale_x=float(scales[0]),
        scale_y=float(scales[1]),
        translate_x_mm=float(shift_mm[0]),
        translate_y_mm=float(shift_mm[1]),
        size=(int(size[0]), int(size[1])),
        um_per_px=section.spacing_mm * 1000.0,
        shear=float(shear),
    )
    moved = np.vstack([moved_by, [0.0, 0.0, 1.0]]) @ np.vstack(
        [denormalized_affine(base, size), [0.0, 0.0, 1.0]]
    )
    return from_params(section, normalized_affine(moved[:2], size), note=note)
