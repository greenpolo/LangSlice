"""The inputs agree on what they take: ``register``'s *moving* takes an array on the plane's
native pixels as ``job.atlas.reslice`` gives one, and ``section.registration_from`` takes a script's
own ``Transform`` as it takes a method's result."""

from __future__ import annotations

import numpy as np
import pytest

from langslice import engines
from langslice.core.geometry.registration import RegistrationResult
from langslice.core.refusal import RefusalCode, RefusedError
from tests.engines.test_channels import Still
from tests.slab_job import POSITIONS, place_affine, slab_job

FIRST = next(iter(POSITIONS))


def test_a_moving_array_on_the_native_plane_is_read_as_the_reslice_it_came_from() -> None:
    with slab_job() as job:
        place_affine(job, list(POSITIONS))
        section = job.section(FIRST)
        cut = np.asarray(job.atlas.reslice(section.slice_plane).array)
        by_name, by_array = Still(), Still()
        engines.register(section, by_name)
        engines.register(section, by_array, moving=cut)
        assert np.array_equal(by_array.seen[0][0].moving, by_name.seen[0][0].moving)
        wrong = engines.register(section, Still(), moving=cut[1:])
        assert wrong.failed[0].refusal.code == RefusalCode.BAD_ARGUMENT
        assert "native pixels" in str(wrong.failed[0].refusal)


def test_a_scripts_own_transform_makes_the_registration_its_result_would() -> None:
    with slab_job() as job:
        place_affine(job, list(POSITIONS))
        section = job.section(FIRST)
        placement = section.transform()
        own = section.registration_from(placement)
        made = section.registration_from(RegistrationResult(placement, "script"))
        assert own.transform is not None and made.transform is not None
        assert np.allclose(own.transform.params, made.transform.params)
        assert own.transform.kind == "script"
        with pytest.raises(RefusedError) as refused:
            section.registration_from(np.eye(3))
        assert refused.value.code == RefusalCode.BAD_ARGUMENT
