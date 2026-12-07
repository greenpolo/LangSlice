"""The changing tools' descriptions: positions, transforms, damage and masks.

Each tool's description is data, read as
:mod:`~langslice.tools.descriptions.description` says.
"""

from __future__ import annotations

from typing import Literal

from langslice.job.settings.tools_on import ToolsOn
from langslice.tools.arguments import (
    CuttingAngles,
    SectionPosition,
    SectionTransform,
)
from langslice.tools.descriptions.description import (
    PICTURE_SIZE,
    REQUIRED,
    Argument,
    Offered,
    PerCap,
    ToolDescription,
)

MaskSource = Literal["em", "fit"]


def _position_rules(on: ToolsOn) -> str:
    try_tilt = on.say("grep_atlas_view", " Preview angles with grep_atlas_view.")
    return (
        "Positions are atlas mm (clamped); stack order follows positions. Cutting angles apply "
        "stack-wide and must be written alone or with all sections' positions (partial sections "
        f"+ angles refused).{try_tilt} One undoable write."
    )


def _mark_damage_body(on: ToolsOn) -> str:
    landmarks = on.say("landmark_triangulation", " (use landmarks for displaced pieces)")
    return (
        "Marks move with registration and take effect on the next fit (leaving current transform "
        "and deformation unchanged). Mark only large missing or folded regions (never fitted); "
        f"not small tears, holes, low contrast, or intact shifted tissue{landmarks}. "
        "One undoable write."
    )


POSITION_SECTIONS = ToolDescription(
    summary="Set section positions along the slicing axis and/or stack cutting angles.",
    body=(
        _position_rules,
        "Pitch/yaw 0 is flat; an edge D mm from centre shifts ~D*tan(angle) mm. "
        "Positive angles put larger mm at:\n"
        "- coronal: pitch -> top; yaw -> right\n"
        "- sagittal: pitch -> left; yaw -> bottom\n"
        "- horizontal: pitch -> bottom; yaw -> left\n"
        "Negative angles tilt opposite.",
    ),
    arguments={
        "sections": Argument(
            list[SectionPosition],
            [],
            "Sections and target positions in mm.",
            offered=Offered.POSITIONING,
        ),
        "cutting_angles": Argument(
            CuttingAngles,
            {},
            "Stack-wide tilt (empty=unchanged).",
        ),
        "view": Argument(
            bool,
            True,
            "Return positioning picture.",
            offered=Offered.VIEW_CHOSEN,
        ),
        "resolution": PICTURE_SIZE,
    },
)

INTERACTIVE_TRANSFORM = ToolDescription(
    summary="Set sections' orientation and in-plane transform by hand.",
    body=(
        "Values are absolute; omitted keys keep current values (identity if unset). "
        "Applies rotate_quarter before flip; changing orientation preserves other transform "
        "values. Any change clears deformation. One undoable write; image files are never "
        "modified.",
    ),
    arguments={
        "sections": Argument(
            list[SectionTransform],
            REQUIRED,
            "${count} objects (each section once): flip (L-R mirror), rotate_quarter "
            "(0/90/180/270 deg CCW), rotation_deg (CCW) and scale_x/scale_y about canvas centre, "
            "shear (horizontal slant before rotation, scale_x units per distance below centre), "
            "translate_x_mm (right), translate_y_mm (down). Moves tissue on fixed atlas (larger "
            "scale draws tissue larger relative to borders).",
        ),
        "view": Argument(
            bool,
            True,
            "Return overlays.",
            offered=Offered.VIEW_CHOSEN,
        ),
        "resolution": PICTURE_SIZE,
    },
    slots={"count": PerCap(capped="1-4", uncapped="1+")},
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

MAKE_MASK = ToolDescription(
    summary="Make, replace, or delete a per-pixel section mask (0-1 weights; fits ignore <0.5).",
    body=(
        "Sorts each section's pixels into tissue/artifact/background at current registration "
        "(separate from atlas damage marks). Stays valid across moves and fits; turning or "
        "flipping invalidates it until remade. Undoable.",
    ),
    arguments={
        "name": Argument(
            str,
            REQUIRED,
            "Mask name (replaces existing).",
        ),
        "sections": Argument(
            list[str],
            [],
            "Filenames (empty=all).",
        ),
        "source": Argument(
            MaskSource,
            "em",
            '"em" sorts now against atlas_image; "fit" copies sorting saved by deformation '
            "(refused if none).",
        ),
        "section_image": Argument(
            str,
            "preprocessed",
            'Image to sort ("em" only).',
        ),
        "atlas_image": Argument(
            str,
            "nissl",
            'Atlas image name ("em" only).',
        ),
        "sorting": Argument(
            dict[str, float],
            {},
            "EM initial values (0-1 brightness): match_sd, background_sd, artifact_sd, "
            'background_mean, artifact_mean ("em" only).',
        ),
        "delete": Argument(
            bool,
            False,
            "Remove mask (ignores other args except name).",
        ),
        "view": Argument(
            bool,
            True,
            "Return previews outlined at 0.5 (${sections_shown}; ringed patches excluded).",
            offered=Offered.VIEW_CHOSEN,
        ),
        "resolution": PICTURE_SIZE,
    },
    slots={
        "sections_shown": PerCap(
            capped="up to 4 across stack",
            uncapped="all sections",
        ),
    },
)

DESCRIPTIONS: dict[str, ToolDescription] = {
    "position_sections": POSITION_SECTIONS,
    "interactive_transform": INTERACTIVE_TRANSFORM,
    "mark_damage": MARK_DAMAGE,
    "make_mask": MAKE_MASK,
}
