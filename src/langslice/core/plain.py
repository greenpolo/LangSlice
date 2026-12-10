"""Numpy scalars as the Python numbers they hold, at the library's edge.

A script computes a size or a count with numpy (``np.int64(512)``,
``np.float32(0.25)``) and passes it on; ``isinstance(value, int)`` refuses
it. :func:`plain_numbers` wraps a public function so every numpy scalar among
its arguments arrives as a plain ``int``, ``float`` or ``bool``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import ParamSpec, TypeVar, cast

import numpy as np

_P = ParamSpec("_P")
_R = TypeVar("_R")


def plain(value: object) -> object:
    """*value*, a numpy scalar turned into the Python number it holds."""
    return value.item() if isinstance(value, np.generic) else value


def plain_numbers(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """*function*, its numpy scalar arguments given as Python numbers."""

    @functools.wraps(function)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        held_args = tuple(plain(value) for value in args)
        held_kwargs = {name: plain(value) for name, value in kwargs.items()}
        return cast("Callable[..., _R]", function)(*held_args, **held_kwargs)

    return wrapper
