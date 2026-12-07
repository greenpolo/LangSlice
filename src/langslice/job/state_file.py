"""The state checkpoint, ``state.json``: the job's record of truth.

This module is the one place a :class:`~langslice.core.stack.stack.Stack`
becomes JSON and comes back (:func:`stack_to_json`,
:func:`stack_from_json`); the stack and its sections declare their own
JSON form (:mod:`langslice.core.stack.part`). Every write saves the full
stack there, atomically (temp file + rename) so a crash mid-write cannot
leave a truncated file. Resume = load the checkpoint and re-seed the agent
with the state it had. Several writers may share one job folder; they take
turns under its write lock (:meth:`langslice.job.job.Job.writing`).

The file carries :data:`STATE_FORMAT_VERSION` under ``format_version`` next
to the state's own fields. A checkpoint of format 5 is read as format 6
(:func:`state_5_to_6`: every section gets its position's source) and one of
format 6 as format 7 (:func:`state_6_to_7`: no section holds a border trace,
the settings name no image model). Format 8 lays a horizontal plane with the
midline down the picture: an older coronal or sagittal checkpoint is read
unchanged and an older horizontal one is refused (:func:`state_7_to_8`). An
older
one was made by a pre-release LangSlice and is refused, as is a newer one,
which asks for a newer LangSlice.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple, cast

from langslice.core.jsonable import JsonObject, JsonValue, to_jsonable
from langslice.core.shared_files import write_json_atomic
from langslice.core.stack.section import FLAT, INPUT, WRITTEN
from langslice.core.stack.stack import Stack
from langslice.job.folder.layout import (
    entries_2_to_3,
    image_model_named,
    settings_1_to_2,
    settings_2_to_3,
)

FORMAT_KEY = "format_version"
STATE_FORMAT_VERSION = 9
OLDEST_FORMAT = 5
BORDER_TRACE_KEY = "border_trace"
ANGLES_KEY = "cutting_angles_deg"
OPTIONAL_ROW_KEYS = ("layers", "masks", "images")


def json_object(text: str) -> JsonObject | None:
    """Return the JSON object a text holds; None for any other JSON value.

    Parameters
    ----------
    text
        One JSON value written as text.

    Returns
    -------
    JsonObject or None
        The object.

    Raises
    ------
    ValueError
        When the text is not JSON.
    """
    data = cast("object", json.loads(text))
    if not isinstance(data, dict):
        return None
    return cast("JsonObject", data)


def stack_to_json(state: Stack) -> dict[str, JsonValue]:
    """Return a stack in its JSON form: the checkpoint's and the result's.

    The cutting angles are written once, on the stack
    (``"cutting_angles_deg": {"pitch", "yaw"}``), when every section shares
    them; when they differ the stack's is null and each section row carries
    its own. A section row leaves out its empty ``layers``, ``masks`` and
    ``images``.

    Parameters
    ----------
    state
        The stack written.

    Returns
    -------
    dict
        The stack's fields in declared order, then ``cutting_angles_deg``.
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


def stack_fields(state: Stack) -> dict[str, JsonValue]:
    """Return the stack's own fields in their JSON form, without its sections.

    Parameters
    ----------
    state
        The stack read.

    Returns
    -------
    dict
        The stack's fields but ``slices``.
    """
    return state.model_dump(mode="json", exclude={"slices"}, fallback=to_jsonable)


def set_stack_fields(state: Stack, fields: JsonObject) -> None:
    """Put some of the stack's own fields back, from their JSON form.

    Parameters
    ----------
    state
        The stack written, in place.
    fields
        Keys of the stack's fields but ``slices``, as :func:`stack_fields`
        gives them.
    """
    read = stack_from_json(fields)
    for key in fields:
        setattr(state, key, getattr(read, key))


def stack_from_json(data: JsonObject) -> Stack:
    """Return the stack a state's JSON form holds.

    A section row without its own angles carries the stack's
    (``cutting_angles_deg`` on the stack, flat without), which is how a
    single-angle state is written.

    Parameters
    ----------
    data
        A form :func:`stack_to_json` writes, without its format version.

    Returns
    -------
    Stack

    Raises
    ------
    ValueError
        Naming any unknown key, or a key that holds a value of the wrong
        type.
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
    """A path converter: absolute paths inside *root* become relative to it
    (POSIX separators); every other path is kept as it is."""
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


def older_format(version: int) -> ValueError:
    """Return the refusal of a checkpoint older than the oldest format read.

    Parameters
    ----------
    version
        The checkpoint's format.

    Returns
    -------
    ValueError
        Its message says a pre-release LangSlice made it and it cannot be
        opened.
    """
    return ValueError(
        "This job folder was made by a pre-release LangSlice (state format "
        f"{version}; this version reads formats {OLDEST_FORMAT} to "
        f"{STATE_FORMAT_VERSION}) and cannot be opened. Start a new job in "
        "another folder."
    )


def state_5_to_6(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-5 state's fields (or a history line's ``slices``) as format 6.

    Every section gets who set its position (``position_source``): the host
    when the job's ``inputs.positions`` names it, else a write. A history
    line's section without a position keeps none.

    Parameters
    ----------
    data
        The fields at format 5; not changed.

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        For a whole state with a section that has no position.
    """
    fields = dict(data)
    rows = fields.get("slices")
    if not rows:
        return fields
    spec = fields.get("spec")
    inputs = spec.get("inputs") if isinstance(spec, Mapping) else None
    positions = inputs.get("positions") if isinstance(inputs, Mapping) else None
    supplied = {str(name) for name in positions} if isinstance(positions, Mapping) else set()
    migrated: list[dict[str, Any]] = []
    for row in rows:
        section = {key: value for key, value in row.items() if key != "position_source"}
        if section.get("position_mm") is None:
            if spec is not None:
                raise ValueError(f"section {section.get('id')} has no position (state format 5)")
            section.pop("position_mm", None)
        else:
            section["position_source"] = INPUT if str(section.get("id")) in supplied else WRITTEN
        migrated.append(section)
    fields["slices"] = migrated
    return fields


def state_6_to_7(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-6 state's fields (or a history line's ``slices``) as format 7.

    No section holds a border trace, and the settings the state keeps name no
    image model (:func:`langslice.job.folder.layout.settings_1_to_2`). A
    deformation fitted to a trace stays: it is a saved record of its own.

    Parameters
    ----------
    data
        The fields at format 6; not changed.

    Returns
    -------
    dict
    """
    fields = dict(data)
    rows = fields.get("slices")
    if isinstance(rows, list):
        fields["slices"] = [
            {key: value for key, value in row.items() if key != BORDER_TRACE_KEY}
            if isinstance(row, Mapping)
            else row
            for row in cast("list[object]", rows)
        ]
    spec = fields.get("spec")
    if isinstance(spec, Mapping):
        fields["spec"] = settings_1_to_2(cast("Mapping[str, Any]", spec))
    return fields


def state_7_to_8(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-7 state's fields (or a history line's ``slices``) as format 8.

    Format 8 lays a horizontal plane with the midline down the picture
    (:func:`langslice.core.space.shown_transposed`); formats up to 7 laid it
    with the anterior-posterior axis across. A horizontal stack's transforms,
    deformations, landmarks and masks are written in the plane's layout, and
    none of them is carried from the old one to the new: such a state is
    refused. A coronal or sagittal stack is unchanged.

    Parameters
    ----------
    data
        The fields at format 7; not changed.

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        For a horizontal stack.
    """
    if data.get("plane") == "horizontal":
        raise ValueError(
            "This horizontal job folder was made before LangSlice drew horizontal "
            "planes with the midline down the picture (state format 7 or older; "
            f"this version writes format {STATE_FORMAT_VERSION}). Its registration is "
            "written in the old layout and cannot be opened. Start a new job in "
            "another folder."
        )
    return dict(data)


def state_8_to_9(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return a format-8 state's fields (or a history line's ``slices``) as format 9.

    From format 9 a region's ``left`` and ``right`` are the animal's
    hemispheres; up to format 8 they named halves of the section's picture.
    Every section's ``damaged_regions`` and the settings'
    ``inputs.damaged_regions`` keep their meaning under the picture halves'
    new names (:func:`langslice.job.folder.layout.entries_2_to_3`).

    Parameters
    ----------
    data
        The fields at format 8; not changed.

    Returns
    -------
    dict
    """
    fields = dict(data)
    rows = fields.get("slices")
    if isinstance(rows, list):
        fields["slices"] = [
            {**row, "damaged_regions": entries_2_to_3(row["damaged_regions"])}
            if isinstance(row, Mapping) and "damaged_regions" in row
            else row
            for row in rows
        ]
    spec = fields.get("spec")
    if isinstance(spec, Mapping):
        fields["spec"] = settings_2_to_3(cast("Mapping[str, Any]", spec))
    return fields


def dropped_from_6(data: Mapping[str, Any]) -> str:
    """Return what :func:`state_6_to_7` drops of a state that used an image model.

    Parameters
    ----------
    data
        The fields at format 6.

    Returns
    -------
    str
        One line naming the sections whose border trace is dropped and the
        image-model settings dropped; empty when the state held neither.
    """
    rows = data.get("slices")
    traced = [
        str(row.get("id"))
        for row in (cast("list[object]", rows) if isinstance(rows, list) else [])
        if isinstance(row, Mapping) and row.get(BORDER_TRACE_KEY) is not None
    ]
    spec = data.get("spec")
    named = image_model_named(cast("Mapping[str, Any]", spec)) if isinstance(spec, Mapping) else []
    if not traced and not named:
        return ""
    dropped = []
    if traced:
        dropped.append(f"the border trace of {', '.join(traced)}")
    if named:
        dropped.append(f"the settings {', '.join(named)}")
    return (
        "This job was made with trace_borders, which this LangSlice does not have: "
        f"{' and '.join(dropped)} dropped; every applied deformation is kept."
    )


def upgraded_row(version: int, row: JsonObject) -> JsonObject:
    """Return a history line's section row at the current state format.

    Parameters
    ----------
    version
        The line's ``format_version``.
    row
        The line's section row.

    Returns
    -------
    JsonObject
        *row* itself when it is at the current format.
    """
    if version == STATE_FORMAT_VERSION:
        return row
    held: Mapping[str, Any] = {"slices": [row]}
    if version < 6:
        held = state_5_to_6(held)
    if version < 7:
        held = state_6_to_7(held)
    if version < 8:
        held = state_7_to_8(held)
    return state_8_to_9(held)["slices"][0]


class Checkpoint(NamedTuple):
    """Hold a checkpoint's state fields at the current format.

    Parameters
    ----------
    fields
        The state's fields, without the format version.
    migrations
        The steps that brought an older file to the current format, in
        order; empty for a file at the current format.
    notice
        What the steps dropped that the job had used, in one line; empty
        when they dropped nothing in use.
    """

    fields: dict[str, Any]
    migrations: tuple[str, ...] = ()
    notice: str = ""

    @property
    def upgraded(self) -> bool:
        """Whether the file was of an older format."""
        return bool(self.migrations)


def checkpoint_of(data: Mapping[str, Any]) -> Checkpoint:
    """Return a state file's JSON as the current format.

    Parameters
    ----------
    data
        The file's JSON, with its format version.

    Returns
    -------
    Checkpoint

    Raises
    ------
    ValueError
        For a format older than :data:`OLDEST_FORMAT` (a pre-release
        LangSlice's), a newer one, or an unreadable version.
    """
    version = data.get(FORMAT_KEY, 0)
    if not isinstance(version, int) or isinstance(version, bool) or version < 0:
        raise ValueError(f"Unreadable checkpoint format_version {version!r}")
    if version > STATE_FORMAT_VERSION:
        raise ValueError(
            f"This checkpoint was written by a newer LangSlice (format {version}; this "
            f"version reads format {STATE_FORMAT_VERSION}). Update LangSlice to open it."
        )
    if version < OLDEST_FORMAT:
        raise older_format(version)
    fields = {key: data[key] for key in data if key != FORMAT_KEY}
    migrations: list[str] = []
    notice = ""
    if version < 6:
        fields = state_5_to_6(fields)
        migrations.append(state_5_to_6.__name__)
    if version < 7:
        notice = dropped_from_6(fields)
        fields = state_6_to_7(fields)
        migrations.append(state_6_to_7.__name__)
    if version < 8:
        fields = state_7_to_8(fields)
        migrations.append(state_7_to_8.__name__)
    if version < 9:
        fields = state_8_to_9(fields)
        migrations.append(state_8_to_9.__name__)
    return Checkpoint(fields, tuple(migrations), notice)


def viewer_stack(data: Mapping[str, Any]) -> Stack:
    """Return the stack a ``state.json`` holds, read as a viewer reads it.

    An older format's file is read as the current one in memory; nothing is written.

    Parameters
    ----------
    data
        The file's JSON, with its format version.

    Returns
    -------
    Stack

    Raises
    ------
    ValueError
        For a format that is not read, or a state that does not load.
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
