"""``register`` and ``estimate`` refuse a method no fit could run before any fit does, with what a
method is, instead of failing every candidate with an ``AttributeError``."""

from __future__ import annotations

from typing import Any

import pytest

import langslice
from langslice import engines
from langslice.core.refusal import RefusalCode, RefusedError
from tests.slab_job import POSITIONS, slab_job

FIRST = next(iter(POSITIONS))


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
    with slab_job() as job:
        section = job.section(FIRST)
        for call in (engines.register, engines.estimate):
            with pytest.raises(RefusedError) as refused:
                call(section, method)
            assert refused.value.code == RefusalCode.BAD_ARGUMENT
            assert words in str(refused.value)
