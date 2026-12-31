"""JSON values: their types, and the one function that makes a value one."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias, cast, overload

import numpy as np

JsonValue: TypeAlias = bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"] | None
Json: TypeAlias = bool | int | float | str | Sequence["Json"] | Mapping[str, "Json"] | None
JsonObject: TypeAlias = Mapping[str, Json]


def empty_object() -> JsonObject:
    """A new empty JSON object (a dataclass field's default)."""
    return {}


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
    if isinstance(value, (np.generic, np.ndarray)):
        return to_jsonable(cast("object", value.tolist()))
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        return {str(key): to_jsonable(item) for key, item in mapping.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in cast("Sequence[object]", value)]
    if isinstance(value, (set, frozenset)):
        return [to_jsonable(item) for item in sorted(cast("set[object]", value), key=str)]
    return str(value)
