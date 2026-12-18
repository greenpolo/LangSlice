"""The mark_damage tool's description.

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
        "Mark atlas regions missing or folded over other tissue. stalign, emlddmm, "
        "emlddmm_plane and spomialign leave marked regions out and deepslice leaves the section "
        "out of its vote; stalign_plane and stalign_3d ignore marks, and register leaves them out "
        "only when given moving_mask=~AtlasMask.damage(section). A fit of your own takes the same "
        "marks as AtlasMask.damage(section).on(section, planes), on any plane."
        "\n\n"
        "Marks move with registration and take effect on the next fit (leaving current transform "
        "and deformation unchanged). Mark only large missing or folded regions (never fitted); "
        "not small tears, holes, low contrast, or intact shifted tissue (use landmarks for "
        "displaced pieces). One write."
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
            "of the animal, on either side of the picture as the placement turns it; "
            '"X:shown_left"/'
            '"X:shown_right" or "X:shown_top"/"X:shown_bottom" = that half as the section\'s '
            "picture shows it). "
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
