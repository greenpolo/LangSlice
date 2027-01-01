"""``section.transform_points`` through a registration not written, and its refusals; the
section's own frames are pinned by the placement guard."""

from __future__ import annotations

import numpy as np
import pytest

from langslice.core.refusal import RefusedError
from tests.slab_job import POSITIONS, place_affine, slab_job

SECTION = "s0.png"


def test_a_registration_carries_the_points_at_its_own_plane() -> None:
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [SECTION])
        section = job.section(SECTION)
        width, height = section.fixed_size
        fit = np.array([[0.0, 0.0], [width - 1.0, height - 1.0], [width / 3, height / 2]])
        moved = section.fixed_to_moving.copy()
        moved[0, 2] += 3.0
        registration = section.transform_from(moved)
        native = section.transform_points(fit, src="fixed", dst="native")
        shifted = section.transform_points(
            fit, src="fixed", dst="native", registration=registration
        )
        assert np.allclose(shifted, native + np.array([3, 0]))
        elsewhere = registration.at(position_mm=POSITIONS[SECTION] + 0.1)
        here_um = section.transform_points(
            fit, src="fixed", dst="atlas_um", registration=registration
        )
        there_um = section.transform_points(
            fit, src="fixed", dst="atlas_um", registration=elsewhere
        )
        assert not np.allclose(here_um, there_um)
        warp = section.deformation_from(registration.map)
        with pytest.raises(RefusedError, match="displacement field is not inverted"):
            section.transform_points(here_um, src="atlas_um", dst="fixed", registration=warp)
        with pytest.raises(RefusedError, match="got 'pixels'"):
            section.transform_points(np.zeros((1, 2)), src="pixels", dst="fixed")
        with pytest.raises(RefusedError, match="xy in atlas_um is"):
            section.transform_points(np.zeros((1, 2)), src="atlas_um", dst="fixed")
