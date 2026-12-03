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
        "Positions are atlas mm (clamped); stack order follows positions. Changing position/angles "
        "clears affected deformations. Cutting angles apply stack-wide and must be written alone "
        f"or with all sections' positions (partial sections + angles refused).{try_tilt} "
        "One undoable write."
    )


def _mark_damage_body(on: ToolsOn) -> str:
    landmarks = on.say("landmark_triangulation", " (use landmarks for displaced pieces)")
    return (
        "Excluded automatically by all fits; moves with registration. Mark only large "
        "missing/folded regions (never fitted); not small tears, holes, low contrast, or intact "
        f"shifted tissue{landmarks}. Takes effect on next fit (leaves current registration "
        "unchanged). One undoable write."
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
            "[{id, position_mm}] list.",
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
        "Applies rotate_quarter before flip; changing orientation rebuilds transform on new "
        "orientation. Any change clears deformation. One undoable write; image files are never "
        "modified.",
    ),
    arguments={
        "sections": Argument(
            list[SectionTransform],
            REQUIRED,
            "${count} objects (each section once): flip (L-R mirror), rotate_quarter "
            "(0/90/180/270 deg CCW), rotation_deg (CCW about canvas centre), scale_x/scale_y "
            "(1.0=calibrated), shear (horizontal slant before rotation, scale_x units per "
            "distance below centre), translate_x_mm (right), translate_y_mm (down). Moves tissue "
            "on fixed atlas (larger scale draws tissue larger relative to borders).",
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
            'Acronyms/names/ids (descendants included; ":left"/":right" supported). '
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
        "(separate from atlas damage marks). Survives moves/fits; turning or flipping makes fits "
        "refuse it until remade. Undoable.",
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
            'Atlas image ("nissl"->template fallback; "em" only).',
        ),
        "sorting": Argument(
            dict[str, float],
            {},
            "Optional EM starts (0-1): match_sd, background_sd, artifact_sd, background_mean, "
            'artifact_mean ("em" only).',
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
