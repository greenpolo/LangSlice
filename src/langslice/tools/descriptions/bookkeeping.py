"""The bookkeeping tools' descriptions: notes, history, submit, exports.

Each tool's description is data, read as
:mod:`~langslice.tools.descriptions.description` says.
"""

from __future__ import annotations

from langslice.tools.descriptions.description import (
    REQUIRED,
    Argument,
    ToolDescription,
)

NOTE = ToolDescription(
    summary="Append one line to run notes saved with results.",
    arguments={
        "text": Argument(
            str,
            REQUIRED,
            "Note.",
        ),
    },
)

UNDO = ToolDescription(
    summary="Undo last write(s). One tool call or landed background job is one step.",
    arguments={
        "steps": Argument(
            int,
            1,
            "Steps to undo (newest first).",
        ),
    },
)

REDO = ToolDescription(
    summary="Redo write(s) reversed by undo.",
    arguments={
        "steps": Argument(
            int,
            1,
            "Undone steps to redo.",
        ),
    },
)

SUBMIT = ToolDescription(
    summary="End the run. Call once, last.",
    body=(
        "Waits for running background work. Refuses without changing state if required tasks "
        "are incomplete.",
    ),
    arguments={
        "summary": Argument(
            str,
            REQUIRED,
            "1-2 sentences on what you did.",
        ),
        "notes": Argument(
            list[str],
            REQUIRED,
            "Short observations to keep.",
        ),
        "interval_breaks": Argument(
            list[str],
            REQUIRED,
            "Filenames of sections AFTER a genuine spacing gap (empty if none).",
        ),
    },
)

EXPORT_MAPS = ToolDescription(
    summary=(
        "Write per-section atlas maps and stack exports from current state. "
        "Changes no registration."
    ),
    body=(
        "Writes sections/<name>/{coords.tif, labels.tif, labels_fiji.tif, labels.csv, "
        "residual.tif, maps.json, cells_ccf.csv} plus exports/{quicknii.json, visualign.json, "
        "plugins/} and registration.json. Submit writes stack exports only; this writes "
        "per-section maps. Refused if all named sections are skipped.",
    ),
    arguments={
        "sections": Argument(
            list[str],
            [],
            "Filenames (empty=all).",
        ),
        "full_resolution": Argument(
            bool,
            False,
            "Write maps on original image pixels instead of working copy.",
        ),
    },
)

DESCRIPTIONS: dict[str, ToolDescription] = {
    "note": NOTE,
    "undo": UNDO,
    "redo": REDO,
    "submit": SUBMIT,
    "export_maps": EXPORT_MAPS,
}
