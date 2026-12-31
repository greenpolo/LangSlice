"""The base of the stack's stored shapes: pydantic models that read and write their JSON."""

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


def omitted() -> None:
    """A field defaulting to None that the JSON leaves out while it is None."""
    return Field(default=None, exclude_if=lambda value: value is None)


class Shape(BaseModel):
    """A stored shape; an undeclared key is refused."""

    model_config = ConfigDict(ser_json_inf_nan="constants", extra="forbid")

    def to_json(self) -> dict[str, JsonValue]:
        """The shape as JSON values, fields in declared order."""
        return self.model_dump(mode="json", by_alias=True, fallback=to_jsonable)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Self:
        """The shape *data* holds; ``ValueError`` names a badly typed key."""
        return cls.model_validate(data)


class Part(Shape):
    """A frozen part of a section."""

    model_config = ConfigDict(frozen=True)
