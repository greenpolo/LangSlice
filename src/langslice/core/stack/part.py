"""The base of a stack's stored shapes, which read and write their own JSON."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
)

from langslice.core.jsonable import JsonValue, to_jsonable
from langslice.core.plain import plain

Flag = Annotated[StrictBool, BeforeValidator(plain)]
Whole = Annotated[StrictInt, BeforeValidator(plain)]
Number = Annotated[StrictInt | StrictFloat, BeforeValidator(plain)]
Point = tuple[Number, Number]
Object = Mapping[str, Any]
Written = dict[str, JsonValue]


def _is_none(value: object) -> bool:
    return value is None


def omitted() -> Any:
    """Declare a field, default None, that is left out of the JSON while it is None."""
    return Field(default=None, exclude_if=_is_none)


class Shape(BaseModel):
    """Hold a stored shape that reads and writes its JSON form; an undeclared key is refused."""

    model_config = ConfigDict(ser_json_inf_nan="constants", extra="forbid")

    def to_json(self) -> dict[str, JsonValue]:
        """Return the shape in its JSON form: JSON values only, fields in declared order."""
        return self.model_dump(mode="json", by_alias=True, fallback=to_jsonable)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Self:
        """Return the shape a :meth:`to_json` form holds; ``ValueError`` names a badly typed key."""
        return cls.model_validate(data)


class Part(Shape):
    """Hold a frozen part of a section."""

    model_config = ConfigDict(frozen=True)
