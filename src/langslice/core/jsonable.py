"""JSON values: their types, and the one function that makes a value one."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypeAlias, cast, overload

import numpy as np

JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
Json: TypeAlias = None | bool | int | float | str | Sequence["Json"] | Mapping[str, "Json"]
JsonObject: TypeAlias = Mapping[str, Json]


def empty_object() -> JsonObject:
    """Return a new empty JSON object (a dataclass field's default)."""
    return {}


@overload
def to_jsonable(value: Mapping[str, Json], *, strict: bool = False) -> dict[str, JsonValue]: ...
@overload
def to_jsonable(value: object, *, strict: bool = False) -> JsonValue: ...
def to_jsonable(value: object, *, strict: bool = False) -> JsonValue:
    """Return *value* as JSON values.

    Mappings become dicts with text keys, lists and tuples become lists,
    a numpy number its Python number and a numpy array nested lists.

    With *strict*, a value JSON cannot hold (a set is one) raises ``TypeError``.
    Without it a set becomes a list sorted by each item's text, and anything
    else its text.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        number = cast("object", value.item())
        return to_jsonable(number, strict=strict)
    if isinstance(value, np.ndarray):
        nested = cast("object", value.tolist())
        return to_jsonable(nested, strict=strict)
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        return {str(key): to_jsonable(item, strict=strict) for key, item in mapping.items()}
    if isinstance(value, (list, tuple)):
        items = cast("Sequence[object]", value)
        return [to_jsonable(item, strict=strict) for item in items]
    if strict:
        raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
    if isinstance(value, (set, frozenset)):
        members = cast("set[object]", value)
        return [to_jsonable(item) for item in sorted(members, key=str)]
    return str(value)
