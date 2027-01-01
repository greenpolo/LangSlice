"""A section's made images: each a file under the job folder (never deleted) and how it was
made."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, JsonValue

from langslice.core.stack.part import Part


class RecipeSource(Part):
    """Made by ``look``'s image recipe, which it holds."""

    made_by: Literal["recipe"] = "recipe"
    recipe: dict[str, JsonValue]


class ScriptSource(Part):
    """Made by a script, with its note."""

    made_by: Literal["script"] = "script"
    note: str = ""


class OpeningSource(Part):
    """Made when the job opened, with how it was looked at."""

    made_by: Literal["opening"] = "opening"
    look: JsonValue = None


ImageSource = Annotated[RecipeSource | ScriptSource | OpeningSource, Field(discriminator="made_by")]


class ImageRef(Part):
    """A made image: how (*source*), its *file* relative to the job folder, its pixels'
    *digest* and when it was *made* (ISO 8601)."""

    source: ImageSource
    file: str
    digest: str
    made: str
