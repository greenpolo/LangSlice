"""The base of a stack's stored shapes, which read and write their own JSON."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Self

import numpy as np
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    StrictBool,
    StrictFloat,
    StrictInt,
    model_serializer,
)

from langslice.core.jsonable import JsonValue, to_jsonable


def _plain(value: object) -> object:
    return value.item() if isinstance(value, np.generic) else value


Flag = Annotated[StrictBool, BeforeValidator(_plain)]
Whole = Annotated[StrictInt, BeforeValidator(_plain)]
Number = Annotated[StrictInt | StrictFloat, BeforeValidator(_plain)]
Point = tuple[Number, Number]
Object = Mapping[str, Any]
Written = dict[str, JsonValue]


def _is_none(value: object) -> bool:
    return value is None


def omitted() -> Any:
    """Declare a field, default None, that is left out of the JSON while it is None."""
    return Field(default=None, exclude_if=_is_none)


class Shape(BaseModel):
    """Hold a stored shape that reads and writes its JSON form."""

    model_config = ConfigDict(ser_json_inf_nan="constants")

    def to_json(self) -> dict[str, JsonValue]:
        """Return the shape in its JSON form: JSON values only, fields in declared order."""
        return self.model_dump(mode="json", by_alias=True, fallback=to_jsonable)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Self:
        """Return the shape a :meth:`to_json` form holds; ``ValueError`` names a badly typed key."""
        return cls.model_validate(data)


class Part(Shape):
    """Hold a frozen part of a section, with the keys it does not declare."""

    model_config = ConfigDict(frozen=True, extra="allow")

    def arranged(self, data: dict[str, Any]) -> dict[str, Any]:
        """Return the written fields (declared, then others) in the order a variant is stored in.

        A part whose variants store keys in another order overrides this.
        """
        return data

    @model_serializer(mode="wrap")
    def written(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Write the fields, then the other keys, in :meth:`arranged` order."""
        return self.arranged(handler(self))
