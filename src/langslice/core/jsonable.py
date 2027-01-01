"""JSON values: their types, and the one function that makes a value one."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias, TypeGuard, overload

import numpy as np

JsonValue: TypeAlias = bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"] | None
Json: TypeAlias = bool | int | float | str | Sequence["Json"] | Mapping[str, "Json"] | None
JsonObject: TypeAlias = Mapping[str, Json]


def empty_object() -> JsonObject:
    """A new empty JSON object (a dataclass field's default)."""
    return {}


def _is_mapping(value: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(value, Mapping)


def _is_collection(
    value: object,
) -> TypeGuard[list[object] | tuple[object, ...] | set[object] | frozenset[object]]:
    return isinstance(value, (list, tuple, set, frozenset))


@overload
def to_jsonable(value: Mapping[str, Json]) -> dict[str, JsonValue]: ...
@overload
def to_jsonable(value: object) -> JsonValue: ...
def to_jsonable(value: object) -> JsonValue:
    """*value* as JSON values: mappings as dicts with text keys, lists and tuples as lists, numpy
    numbers and arrays as Python numbers and nested lists, a set as a list sorted by text, and
    anything else as its text."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if issubclass(type(value), (np.generic, np.ndarray)):
        listed: object = np.asarray(value).tolist()
        return to_jsonable(listed)
    if _is_mapping(value):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if _is_collection(value):
        items = sorted(value, key=str) if isinstance(value, (set, frozenset)) else value
        return [to_jsonable(item) for item in items]
    return str(value)
