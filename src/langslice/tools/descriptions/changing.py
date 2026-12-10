"""The changing tools' descriptions: positions, transforms, damage and masks.

Each tool's description is data, read as
:mod:`~langslice.tools.descriptions.description` says.
"""

from __future__ import annotations

from langslice.job.settings.tools_on import ToolsOn
from langslice.tools.descriptions.description import (
    PICTURE_SIZE,
    REQUIRED,
    Argument,
    ToolDescription,
)


def _mark_damage_body(on: ToolsOn) -> str:
    landmarks = on.say("landmark_triangulation", " (use landmarks for displaced pieces)")
    return (
        "Marks move with registration and take effect on the next fit (leaving current transform "
        "and deformation unchanged). Mark only large missing or folded regions (never fitted); "
        f"not small tears, holes, low contrast, or intact shifted tissue{landmarks}. "
        "One undoable write."
    )


MARK_DAMAGE = ToolDescription(
    summary="Mark atlas regions missing or folded over other tissue so fits exclude them.",
    body=(_mark_damage_body,),
    arguments={
        "section": Argument(
            str,
            REQUIRED,
            "Filename.",
        ),
        "regions": Argument(
            list[str],
            REQUIRED,
            'Acronyms/names/ids (descendants included; "X:left"/"X:right" = one hemisphere '
            "of the animal). "
            "Replaces marks; empty clears.",
        ),
        "note": Argument(
            str,
            "",
            "Damage note (user note stays first).",
        ),
        "resolution": PICTURE_SIZE,
    },
    returns="Side-by-side shaded section and atlas preview.",
)


DESCRIPTIONS: dict[str, ToolDescription] = {
    "mark_damage": MARK_DAMAGE,
}
