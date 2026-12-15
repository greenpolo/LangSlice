"""The changing tools' descriptions: positions, transforms, damage and masks.

Each tool's description is data, read as
:mod:`~langslice.verbs.descriptions.description` says.
"""

from __future__ import annotations

from langslice.verbs.descriptions.description import (
    PICTURE_SIZE,
    REQUIRED,
    Argument,
    ToolDescription,
)

MARK_DAMAGE = ToolDescription(
    text=(
        "Mark atlas regions missing or folded over other tissue. The STalign, emlddmm and "
        "SPOmiAlign fits leave marked regions out and DeepSlice leaves the section out of its "
        "vote; a register fit leaves them out only when given moving_mask="
        "~AtlasMask.from_regions(job.atlas.regions(section.damaged_regions))."
        "\n\n"
        "Marks move with registration and take effect on the next fit (leaving current transform "
        "and deformation unchanged). Mark only large missing or folded regions (never fitted); "
        "not small tears, holes, low contrast, or intact shifted tissue (use landmarks for "
        "displaced pieces). One undoable write."
    ),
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
