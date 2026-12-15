"""A fit's task carries arrays and numbers to the worker or the engine
service; the caller's initial transform stays with the caller, so a
``Transform`` of a script's own (a class in its ``__main__``, which another
process cannot import) fits there as any other."""

from __future__ import annotations

import pickle
from typing import Any, NoReturn

import numpy as np
import pytest

from langslice.core.geometry.image import Image
from langslice.core.geometry.transforms import AffineTransform
from langslice.engines import ElastixAffineRegistration, FireantsAffineRegistration
from langslice.engines._elastix import engine as elastix_engine
from langslice.engines._fireants import engine as fireants_engine


class ScriptShift(AffineTransform):
    """A transform class another process cannot rebuild."""

    def __reduce__(self) -> NoReturn:
        raise pickle.PicklingError("ScriptShift lives in the script's __main__")


def _sent(answer: Any) -> Any:
    """An ``executor.run`` that pickles the task as the worker or service
    does, then answers *answer* without fitting."""

    def run(function: Any, *args: Any, **_kwargs: Any) -> Any:
        pickle.dumps((function, args))
        return answer

    return run


def _images() -> tuple[Image, Image]:
    values = np.random.default_rng(0).uniform(0.0, 1.0, (24, 32)).astype(np.float32)
    return Image.from_spacing(values, (0.05, 0.05)), Image.from_spacing(values, (0.05, 0.05))


@pytest.mark.parametrize(
    ("module", "method"),
    [
        (elastix_engine, ElastixAffineRegistration()),
        (fireants_engine, FireantsAffineRegistration()),
    ],
)
def test_a_transform_of_the_scripts_own_stays_out_of_the_task(
    monkeypatch: pytest.MonkeyPatch, module: Any, method: Any
) -> None:
    monkeypatch.setattr(elastix_engine, "elastix_in_workers", lambda: True)
    monkeypatch.setattr(module.executor, "run", _sent((np.eye(3), {}, 0.0, "test")))
    fixed, moving = _images()
    initial = ScriptShift(np.array([[1.0, 0.0, 0.1], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))
    with pytest.raises(pickle.PicklingError):
        pickle.dumps(initial)
    result = method.register(fixed, moving, initial_transform=initial)
    point = np.array([[0.2, 0.3]])
    assert np.allclose(result.transform.transform_points(point), [[0.3, 0.3]])
