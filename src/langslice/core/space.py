"""A BrainGlobe atlas's axes and the cutting planes LangSlice slices it along."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from brainglobe_space import AnatomicalSpace

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas

Plane = Literal["coronal", "sagittal", "horizontal"]

PLANES: tuple[Plane, ...] = ("coronal", "sagittal", "horizontal")


def shown_transposed(plane: Plane) -> bool:
    """Whether a plane is shown with its in-plane atlas axes exchanged: a sagittal plane, which
    would otherwise stand on its nose (coronal and horizontal planes show the midline down)."""
    return plane == "sagittal"


def as_plane(text: str) -> Plane:
    """Return *text* as a cutting plane; ``ValueError`` names the three when it is none."""
    for plane in PLANES:
        if text == plane:
            return plane
    raise ValueError(f"Unsupported plane {text!r}; expected one of {PLANES}")


@dataclass(frozen=True)
class AtlasSpaceContext:
    """An atlas's name, orientation, volume shape and resolution, and the index of its
    anterior-posterior, dorsal-ventral and medial-lateral axes."""

    atlas_name: str
    orientation: str
    shape: tuple[int, int, int]
    resolution_um: tuple[float, float, float]
    space: AnatomicalSpace
    ap_axis_index: int
    dv_axis_index: int
    ml_axis_index: int


def atlas_space_context(atlas: BrainAtlas) -> AtlasSpaceContext:
    """The axes, shape and resolution of *atlas*, worked out once for it."""
    return atlas.space


@dataclass(frozen=True)
class AtlasFacts:
    """An atlas's name, version, orientation, shape and resolution, as the exports name it."""

    name: str
    version: str | None
    orientation: str
    shape: tuple[int, int, int]
    resolution_um: tuple[float, float, float]


def atlas_facts(atlas: BrainAtlas) -> AtlasFacts:
    """*atlas*'s :class:`AtlasFacts`."""
    context = atlas.space
    return AtlasFacts(
        name=context.atlas_name,
        version=atlas.facts.version,
        orientation=context.orientation,
        shape=context.shape,
        resolution_um=context.resolution_um,
    )


def space_context(
    atlas_name: str,
    orientation: str,
    shape: tuple[int, int, int],
    resolution_um: tuple[float, float, float],
) -> AtlasSpaceContext:
    """The axes of an atlas of *orientation*, *shape* and *resolution_um*. ``ValueError`` when
    its anterior-posterior axis does not run anterior to posterior."""
    space = AnatomicalSpace(origin=orientation, shape=shape, resolution=resolution_um)
    ap_axis_index = space.get_axis_idx("sagittal")
    dv_axis_index = space.get_axis_idx("vertical")
    ml_axis_index = space.get_axis_idx("frontal")
    if space.origin_string[ap_axis_index] != "a":
        raise ValueError(
            f"Atlas '{atlas_name}' orientation '{space.origin_string}' is not supported. "
            + "LangSlice requires the AP axis to increase from anterior to posterior."
        )
    return AtlasSpaceContext(
        atlas_name=atlas_name,
        orientation=space.origin_string,
        shape=shape,
        resolution_um=resolution_um,
        space=space,
        ap_axis_index=ap_axis_index,
        dv_axis_index=dv_axis_index,
        ml_axis_index=ml_axis_index,
    )


def slice_axis_index(context: AtlasSpaceContext, plane: Plane) -> int:
    """The index of the axis normal to *plane*."""
    axes = {"coronal": context.ap_axis_index, "sagittal": context.ml_axis_index}
    return axes.get(plane, context.dv_axis_index)


AXIS_ENDS: dict[str, tuple[str, str]] = {
    "a": ("anterior", "posterior"),
    "p": ("posterior", "anterior"),
    "s": ("superior", "inferior"),
    "i": ("inferior", "superior"),
    "l": ("left", "right"),
    "r": ("right", "left"),
}
"""Each BrainGlobe orientation letter's ``(low, high)`` ends: where index 0 sits, then where the
axis runs to."""


def slice_axis_ends(context: AtlasSpaceContext, plane: Plane) -> tuple[str, str]:
    """The anatomical end the axis normal to *plane* starts at (0 mm), then the one it runs to."""
    return AXIS_ENDS[context.space.origin_string[slice_axis_index(context, plane)]]
