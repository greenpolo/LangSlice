"""A BrainGlobe atlas's axes and the cutting planes LangSlice slices it along."""

import contextlib
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

from brainglobe_space import AnatomicalSpace

Plane = Literal["coronal", "sagittal", "horizontal"]

PLANES: tuple[Plane, ...] = ("coronal", "sagittal", "horizontal")


def shown_transposed(plane: Plane) -> bool:
    """Tell whether a plane is shown with its two in-plane atlas axes exchanged.

    A plane cut flat off the volume has the lower atlas axis down its rows:
    a coronal plane shows dorsal up and a horizontal plane nose up, each with
    the midline down the picture. A sagittal plane would stand on its nose,
    so its axes are exchanged and it lies with the anterior-posterior axis
    across. True for a sagittal plane.
    """
    return plane == "sagittal"


def as_plane(text: str) -> Plane:
    """Return *text* as a cutting plane; ``ValueError`` names the three when it is none."""
    if text in PLANES:
        return cast("Plane", text)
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


class Volume(Protocol):
    """An atlas volume, as far as its shape."""

    @property
    def shape(self) -> tuple[int, ...]: ...


class SpacedAtlas(Protocol):
    """What :func:`atlas_space_context` reads of an atlas (a ``BrainGlobeAtlas``)."""

    @property
    def atlas_name(self) -> str: ...
    @property
    def orientation(self) -> str: ...
    @property
    def template(self) -> Volume: ...
    @property
    def resolution(self) -> Sequence[float]: ...


_context_cache: weakref.WeakKeyDictionary[SpacedAtlas, AtlasSpaceContext] = (
    weakref.WeakKeyDictionary()
)


def atlas_space_context(atlas: SpacedAtlas) -> AtlasSpaceContext:
    """The axes, shape and resolution of *atlas*, worked out once for an atlas object.

    The shape is the template's, and a BrainGlobe atlas's template is a file opened at each
    read, while one picture asks for the context some thirty times. The context is kept while
    the atlas object lives; an object that cannot be a weak key is asked every time.
    ``ValueError`` for an atlas that is not 3-D or whose anterior-posterior axis does not run
    anterior to posterior.
    """
    try:
        return _context_cache[atlas]
    except (KeyError, TypeError):
        context = _space_context(atlas)
    with contextlib.suppress(TypeError):
        _context_cache[atlas] = context
    return context


@dataclass(frozen=True)
class AtlasFacts:
    """An atlas's name, version, orientation, shape and resolution, as the exports name it."""

    name: str
    version: str | None
    orientation: str
    shape: tuple[int, int, int]
    resolution_um: tuple[float, float, float]


def atlas_facts(atlas: SpacedAtlas) -> AtlasFacts:
    """*atlas*'s :class:`AtlasFacts`."""
    context = atlas_space_context(atlas)
    metadata = getattr(atlas, "metadata", None)
    version = metadata.get("version") if isinstance(metadata, dict) else None
    return AtlasFacts(
        name=context.atlas_name,
        version=None if version is None else str(version),
        orientation=context.orientation,
        shape=context.shape,
        resolution_um=context.resolution_um,
    )


def _space_context(atlas: SpacedAtlas) -> AtlasSpaceContext:
    atlas_name = str(atlas.atlas_name)
    shape, resolution = tuple(atlas.template.shape), tuple(atlas.resolution)
    if len(shape) != 3 or len(resolution) != 3:
        raise ValueError(f"Expected a 3D atlas, got shape={shape}, resolution={resolution}")
    shape = (int(shape[0]), int(shape[1]), int(shape[2]))
    resolution_um = (float(resolution[0]), float(resolution[1]), float(resolution[2]))
    space = AnatomicalSpace(origin=str(atlas.orientation), shape=shape, resolution=resolution_um)
    ap_axis_index = space.get_axis_idx("sagittal")
    dv_axis_index = space.get_axis_idx("vertical")
    ml_axis_index = space.get_axis_idx("frontal")
    ap_axis_letter = space.origin[ap_axis_index]
    if ap_axis_letter != "a":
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
    """Return the axis index normal to the given slicing plane."""
    match plane:
        case "coronal":
            return context.ap_axis_index
        case "sagittal":
            return context.ml_axis_index
        case "horizontal":
            return context.dv_axis_index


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
    """(low, high) anatomical ends of the axis normal to *plane*.

    Positions are measured from index 0: the first name is what 0 mm sits at,
    the second what positions increase toward.
    """
    return AXIS_ENDS[context.space.origin[slice_axis_index(context, plane)]]
