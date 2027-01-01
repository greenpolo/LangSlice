"""Numpy scalars as the Python numbers they hold, at the library's edge: ``np.int64(512)`` fails
``isinstance(value, int)``."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import numpy as np

_P = ParamSpec("_P")
_R = TypeVar("_R")


def plain(value: object) -> object:
    """*value*, a numpy scalar turned into the Python number it holds."""
    return np.asarray(value).item() if issubclass(type(value), np.generic) else value


def plain_numbers(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """*function*, its numpy scalar arguments given as Python numbers."""

    @functools.wraps(function)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        plain_args = [plain(value) for value in args]
        plain_kwargs = {name: plain(value) for name, value in kwargs.items()}
        unchecked: Callable[..., _R] = function
        return unchecked(*plain_args, **plain_kwargs)

    return wrapper
