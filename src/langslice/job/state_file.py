"""The state checkpoint, ``state.json``: the job's record of truth."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple, cast

from langslice.core.jsonable import JsonObject, JsonValue
from langslice.core.stack.section import FLAT
from langslice.core.stack.stack import Stack
from langslice.runtime.files import write_json_atomic

FORMAT_KEY = "format_version"
STATE_FORMAT_VERSION = 10
ANGLES_KEY = "cutting_angles_deg"
OPTIONAL_ROW_KEYS = ("layers", "images")


def json_object(text: str) -> JsonObject | None:
    """The JSON object *text* holds; None for any other JSON value; ``ValueError`` for non-JSON."""
    data = cast("object", json.loads(text))
    if not isinstance(data, dict):
        return None
    return cast("JsonObject", data)


def stack_to_json(state: Stack) -> dict[str, JsonValue]:
    """A stack in its JSON form, the checkpoint's and the result's.

    The cutting angles are written once, on the stack (``"cutting_angles_deg":
    {"pitch", "yaw"}``), when every section shares them; otherwise the stack's is null
    and each section row carries its own. A section row leaves out its empty ``layers``
    and ``images``.
    """
    data = state.to_json()
    rows = cast("list[dict[str, JsonValue]]", data["slices"])
    angles: JsonValue = None
    if not state.mixed_angles:
        angles = {"pitch": FLAT[0], "yaw": FLAT[1]}
        if rows:
            angles = rows[0][ANGLES_KEY]
        for row in rows:
            del row[ANGLES_KEY]
    for row in rows:
        for key in OPTIONAL_ROW_KEYS:
            if not row[key]:
                del row[key]
    data[ANGLES_KEY] = angles
    return data


def stack_from_json(data: JsonObject) -> Stack:
    """The stack a state's JSON form holds (without its format version).

    A section row without its own angles carries the stack's. ``ValueError`` naming any
    unknown key, or a key of the wrong type.
    """
    shared = data.get(ANGLES_KEY)
    fields: dict[str, object] = {key: value for key, value in data.items() if key != ANGLES_KEY}
    rows = fields.get("slices")
    if isinstance(shared, Mapping) and isinstance(rows, list):
        fields["slices"] = [
            {**row, ANGLES_KEY: shared}
            if isinstance(row, Mapping) and not isinstance(row.get(ANGLES_KEY), Mapping)
            else row
            for row in cast("list[object]", rows)
        ]
    return Stack.from_json(fields)


def write_checkpoint(state: Stack, path: str) -> None:
    """Write *state* to *path* atomically, versioned."""
    write_json_atomic(path, {FORMAT_KEY: STATE_FORMAT_VERSION, **stack_to_json(state)})


def relative_to(root: str | os.PathLike[str]) -> Callable[[str], str]:
    """A path converter: paths inside *root* become relative (POSIX separators), others stay."""
    bases = list(dict.fromkeys((os.path.abspath(root), os.path.realpath(root))))

    def convert(value: str) -> str:
        if not os.path.isabs(value):
            return value
        for base in bases:
            for spelled in dict.fromkeys((os.path.abspath(value), os.path.realpath(value))):
                try:
                    inside = os.path.commonpath([spelled, base]) == base
                except ValueError:
                    continue
                if inside:
                    return os.path.relpath(spelled, base).replace(os.sep, "/")
        return value

    return convert


class Checkpoint(NamedTuple):
    """A checkpoint's state fields, without the format key."""

    fields: dict[str, Any]


def checkpoint_of(data: Mapping[str, Any]) -> Checkpoint:
    """Return a state file's JSON as a checkpoint; ``ValueError`` for another format."""
    version = data.get(FORMAT_KEY, 0)
    if not isinstance(version, int) or isinstance(version, bool) or version < 0:
        raise ValueError(f"Unreadable checkpoint format_version {version!r}")
    if version > STATE_FORMAT_VERSION:
        raise ValueError(
            f"This checkpoint was written by a newer LangSlice (format {version}; this "
            f"version reads format {STATE_FORMAT_VERSION}). Update LangSlice to open it."
        )
    if version < STATE_FORMAT_VERSION:
        raise ValueError(
            "This job folder was made by a LangSlice older than 0.3.0 (state format "
            f"{version}; this version reads format {STATE_FORMAT_VERSION}) and cannot be "
            "opened. Start a new job in another folder."
        )
    return Checkpoint({key: data[key] for key in data if key != FORMAT_KEY})


def viewer_stack(data: Mapping[str, Any]) -> Stack:
    """The stack a ``state.json`` holds, read as a viewer reads it.

    ``ValueError`` for a format that is not read, or a state that does not load.
    """
    return stack_from_json(checkpoint_of(data).fields)


def read_checkpoint(path: str) -> Checkpoint | None:
    """Return a checkpoint's state fields (:func:`checkpoint_of`); None if there is no file."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a stack state")
    return checkpoint_of(cast("dict[str, Any]", data))
