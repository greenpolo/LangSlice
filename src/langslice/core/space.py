from dataclasses import dataclass
from typing import Literal

from brainglobe_space import AnatomicalSpace

Plane = Literal["coronal", "sagittal", "horizontal"]

PLANES: tuple[Plane, ...] = ("coronal", "sagittal", "horizontal")


def shown_transposed(plane: Plane) -> bool:
    """Tell whether a plane is shown with its two in-plane atlas axes exchanged.

    A plane cut flat off the volume has the lower atlas axis down its rows.
    That shows a coronal plane dorsal up with the midline down the picture,
    and a horizontal plane nose up with the midline down the picture, the
    hemispheres mirrored left and right. A sagittal plane would stand on its
    nose, so its axes are exchanged and it lies with the anterior-posterior
    axis across. Every reader of a plane's layout asks here.

    Parameters
    ----------
    plane
        The cutting plane.

    Returns
    -------
    bool
        True for a sagittal plane.
    """
    return plane == "sagittal"


def as_plane(text: str) -> Plane:
    """Return *text* as a cutting plane, checked once where it comes in.

    Parameters
    ----------
    text
        The plane as a job file or a caller wrote it.

    Returns
    -------
    Plane
        The same word, now one of :data:`PLANES`.

    Raises
    ------
    ValueError
        When *text* is not a cutting plane; the message names the three.
    """
    for plane in PLANES:
        if text == plane:
            return plane
    raise ValueError(f"Unsupported plane {text!r}; expected one of {PLANES}")


@dataclass(frozen=True)
class AtlasSpaceContext:
    atlas_name: str
    orientation: str
    shape: tuple[int, int, int]
    resolution_um: tuple[float, float, float]
    space: AnatomicalSpace
    ap_axis_index: int
    dv_axis_index: int
    ml_axis_index: int


def _shape3d(volume: object) -> tuple[int, int, int]:
    shape = getattr(volume, "shape", None)
    if not isinstance(shape, tuple) or len(shape) != 3:
        raise ValueError(f"Expected a 3D atlas volume, got shape={shape}")
    return int(shape[0]), int(shape[1]), int(shape[2])


def _resolution3d_um(resolution: object) -> tuple[float, float, float]:
    if not isinstance(resolution, (tuple, list)) or len(resolution) != 3:
        raise ValueError(f"Expected 3-axis atlas resolution, got {resolution!r}")
    return float(resolution[0]), float(resolution[1]), float(resolution[2])


def atlas_space_context(atlas: object) -> AtlasSpaceContext:
    atlas_name = str(getattr(atlas, "atlas_name", "unknown"))
    orientation = str(getattr(atlas, "orientation", ""))
    shape = _shape3d(getattr(atlas, "template", None))
    resolution_um = _resolution3d_um(getattr(atlas, "resolution", None))
    space = AnatomicalSpace(
        origin=orientation,
        shape=shape,
        resolution=resolution_um,
    )
    ap_axis_index = space.get_axis_idx("sagittal")
    dv_axis_index = space.get_axis_idx("vertical")
    ml_axis_index = space.get_axis_idx("frontal")
    ap_axis_letter = space.origin[ap_axis_index]
    if ap_axis_letter != "a":
        raise ValueError(
            f"Atlas '{atlas_name}' orientation '{space.origin_string}' is not supported. "
            + "LangSlice currently requires AP axis to increase from anterior to posterior."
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
    if plane == "coronal":
        return context.ap_axis_index
    if plane == "sagittal":
        return context.ml_axis_index
    if plane == "horizontal":
        return context.dv_axis_index
    raise ValueError(f"Unknown plane: {plane!r}")


_AXIS_ENDS = {
    "a": ("anterior", "posterior"),
    "p": ("posterior", "anterior"),
    "s": ("superior", "inferior"),
    "i": ("inferior", "superior"),
    "l": ("left", "right"),
    "r": ("right", "left"),
}


def slice_axis_ends(context: AtlasSpaceContext, plane: Plane) -> tuple[str, str]:
    """(low, high) anatomical ends of the axis normal to *plane*.

    Positions along that axis are measured from index 0, so the first name is
    what 0 mm sits at and the second is what positions increase toward. A
    coronal plane on a supported atlas always answers ("anterior",
    "posterior") — :func:`atlas_space_context` refuses any other AP order.
    """
    return _AXIS_ENDS[context.space.origin[slice_axis_index(context, plane)]]
