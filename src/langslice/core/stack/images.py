"""A section's references to its files: made images and layers.

Each names a file under the job folder by its path relative to it. The
files are never deleted.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, JsonValue

from langslice.core.stack.part import Part


class RecipeSource(Part):
    """An image made by a recipe (``look``'s image recipe), which it holds."""

    made_by: Literal["recipe"] = "recipe"
    recipe: dict[str, JsonValue]


class ScriptSource(Part):
    """An image a script made, with the script's note."""

    made_by: Literal["script"] = "script"
    note: str = ""


class OpeningSource(Part):
    """An image made when the job opened, with how it was looked at."""

    made_by: Literal["opening"] = "opening"
    look: JsonValue = None


ImageSource = Annotated[RecipeSource | ScriptSource | OpeningSource, Field(discriminator="made_by")]


class ImageRef(Part):
    """Hold a made section image: *source* is how it was made, *file* the image file, *digest*
    the digest of its pixels, *made* when, as ISO 8601 text."""

    source: ImageSource
    file: str
    digest: str
    made: str


LayerKind = Literal["points", "lines", "labels", "scalar", "picture"]


class LayerRef(Part):
    """Hold a layer a script left on a section.

    *id* is ``<tool>/<number>``, unique in the job; *name* is replaced by a newer layer of the
    same name; *kind* what it holds; *frame* is the frame its coordinates are in; *file* is the
    layer file relative to the job folder; *tool*, *call* and *created* say who made it
    (``script``), the call that did and when (ISO 8601 text).
    """

    id: str
    name: str
    kind: LayerKind
    frame: str
    file: str
    tool: str
    call: str
    created: str
