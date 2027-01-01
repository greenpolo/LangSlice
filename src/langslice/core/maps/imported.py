"""A linear registration made elsewhere, as LangSlice's own placement terms."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from langslice.core.atlas.planes import AtlasPlanes, SlicePlane, build_rotation_matrix, plane_axes
from langslice.core.geometry.affine import decompose_affine, orientation_matrix, turned
from langslice.core.geometry.linear_placement import Anchoring, anchoring_of, plane_px_per_mm
from langslice.core.maps.section_maps import SWAP, physical_of
from langslice.core.space import Plane, atlas_space_context
from langslice.core.stack.affine import PhysicalAffine
from langslice.core.stack.section import ROTATIONS

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas

ANGLE_EPSILON_DEG = 1e-6
MAX_TILT_DEG = 45.0


def implied_pixel_size_um(pixel_to_atlas_um: npt.ArrayLike) -> float:
    """Micrometres per pixel the map implies: the square root of the atlas area
    one pixel covers.
    """
    matrix = np.asarray(pixel_to_atlas_um, dtype=np.float64)
    return float(math.sqrt(np.linalg.norm(np.cross(matrix[:, 0], matrix[:, 1]))))


def plane_angles(normal: np.ndarray, atlas: BrainAtlas, plane: Plane) -> tuple[float, float]:
    """``(pitch_deg, yaw_deg)`` of the plane whose PHYSICAL normal (atlas axis
    order) is *normal*: the inverse of the basis
    :func:`langslice.core.atlas.planes.build_rotation_matrix` builds.
    ``ValueError`` beyond :data:`MAX_TILT_DEG`.
    """
    normal_axis, row_axis, col_axis = plane_axes(atlas, plane)
    unit = np.asarray(normal, dtype=np.float64) / np.linalg.norm(normal)
    if unit[normal_axis] < 0:
        unit = -unit
    tilt = math.degrees(math.acos(min(1.0, float(unit[normal_axis]))))
    if tilt > MAX_TILT_DEG:
        raise ValueError(
            f"the registered plane is tilted {tilt:.1f} degrees from a "
            f"{plane} section (at most {MAX_TILT_DEG:.0f})"
        )
    axes = np.eye(3)
    s_row = float(np.cross(axes[col_axis], axes[normal_axis])[row_axis])
    s_col = float(np.cross(axes[row_axis], axes[normal_axis])[col_axis])
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, s_row * float(unit[row_axis])))))
    yaw = math.degrees(math.atan2(s_col * float(unit[col_axis]), float(unit[normal_axis])))
    pitch = 0.0 if abs(pitch) < ANGLE_EPSILON_DEG else pitch
    yaw = 0.0 if abs(yaw) < ANGLE_EPSILON_DEG else yaw
    check = build_rotation_matrix(pitch, yaw, row_axis=row_axis, col_axis=col_axis)
    miss = np.linalg.norm(np.cross(check[:, normal_axis], unit))
    if miss > math.radians(1e-3):
        raise ValueError("the cutting angles do not reproduce the registered plane")
    return pitch, yaw


@dataclass(frozen=True)
class RecoveredPlacement:
    """One section's placement in LangSlice's terms: the ``plane`` it cuts the atlas at, its
    orientation (``rotation_deg``, ``flip``) and its ``transform`` (the anchoring with its
    affine parameters); ``out_of_plane_um`` is the largest distance, over the image's four
    corners, between the given map and the plane LangSlice draws (what was projected away on a
    plane the caller fixed)."""

    plane: SlicePlane
    rotation_deg: int
    flip: bool
    fraction_to_plane_mm: Anchoring
    physical: PhysicalAffine
    out_of_plane_um: float


def placement_from_pixel_map(
    pixel_to_atlas_um: npt.ArrayLike,
    *,
    atlas: BrainAtlas,
    plane: Plane,
    file_size: tuple[int, int],
    file_um_per_px: float,
    orientation: tuple[int, bool] | None = None,
    at: tuple[float, float, float] | None = None,
) -> RecoveredPlacement:
    """LangSlice's placement of a section whose image file (of *file_size*) has its pixel
    ``[row, col, 1]`` (centres at integers) at the atlas micrometres the 3x3
    *pixel_to_atlas_um* gives, its affine parameters read at *file_um_per_px*.

    *orientation* ``(rotation_deg, flip)`` fixes the quarter turn and flip; None chooses them:
    of the eight, the one that does not mirror and turns least (on an exact tie the smaller
    quarter turn, unflipped first). *at* ``(position_mm, pitch_deg, yaw_deg)`` fixes the plane
    instead of the map's own, the map then projected onto it (least squares). ``ValueError``
    for a degenerate map, a plane of another orientation, or a flat plane outside the volume.
    """
    matrix = np.asarray(pixel_to_atlas_um, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("pixel_to_atlas_um must be a finite 3x3 matrix")
    if not np.isfinite(file_um_per_px) or file_um_per_px <= 0:
        raise ValueError("the pixel size must be finite and positive")
    cut, exact_normal = _cut_plane(matrix, atlas, plane, at)
    planes = AtlasPlanes.at(atlas, plane, cut.position_mm, cut.pitch_deg, cut.yaw_deg)
    native_to_um = planes.pixel_to_um()[:, [1, 0, 2]]
    pinv = np.linalg.pinv(native_to_um[:, :2])
    shift = pinv @ (matrix[:, 2] - native_to_um[:, 2])
    file_to_native_rc = np.vstack([np.column_stack([pinv @ matrix[:, :2], shift]), [0, 0, 1]])
    edges = ((-0.5, file_size[1] - 0.5), (-0.5, file_size[0] - 0.5))
    corners = np.array([[row, col, 1.0] for row in edges[0] for col in edges[1]]).T
    drawn = native_to_um @ file_to_native_rc @ corners
    out_of_plane = float(np.abs(exact_normal @ (matrix @ corners - drawn)).max())
    file_to_mm = np.linalg.inv(plane_px_per_mm(planes)) @ SWAP @ file_to_native_rc @ SWAP
    turns = [(rotation, flip) for flip in (False, True) for rotation in ROTATIONS]
    oriented = {
        turn: file_to_mm @ np.linalg.inv(orientation_matrix(file_size, turn[0], flip=turn[1]))
        for turn in turns
    }
    if orientation is None:
        parts = {turn: decompose_affine(oriented[turn][:2]) for turn in turns}
        rotation, flip = min(
            turns, key=lambda turn: (parts[turn].mirrored, abs(parts[turn].rotation_deg), turn)
        )
    else:
        rotation, flip = int(orientation[0]) % 360, bool(orientation[1])
        if rotation not in ROTATIONS:
            raise ValueError(f"rotation_deg must be one of {list(ROTATIONS)}")
    shown = turned(file_size, rotation)
    anchoring = anchoring_of(plane_px_per_mm(planes) @ oriented[rotation, flip], shown, planes)
    return RecoveredPlacement(
        plane=cut,
        rotation_deg=rotation,
        flip=flip,
        fraction_to_plane_mm=anchoring,
        physical=physical_of(anchoring, shown, file_um_per_px / 1000.0, planes),
        out_of_plane_um=out_of_plane,
    )


def _cut_plane(
    matrix: np.ndarray, atlas: BrainAtlas, plane: Plane, at: tuple[float, float, float] | None
) -> tuple[SlicePlane, np.ndarray]:
    """The plane *matrix* (pixel to atlas micrometres) lies in, or the fixed plane *at*, and its
    physical normal; the position is where the plane crosses the volume's in-plane centre."""
    normal = np.cross(matrix[:, 0], matrix[:, 1])
    if np.linalg.norm(normal) <= 1e-12 * max(1.0, float(np.abs(matrix[:, :2]).max()) ** 2):
        raise ValueError("the map is degenerate (its image axes are parallel)")
    pitch, yaw = plane_angles(normal, atlas, plane) if at is None else (float(at[1]), float(at[2]))
    normal_axis, row_axis, col_axis = plane_axes(atlas, plane)
    rotation = build_rotation_matrix(pitch, yaw, row_axis=row_axis, col_axis=col_axis)
    exact_normal = rotation[:, normal_axis]
    if at is not None:
        return SlicePlane(float(at[0]), pitch, yaw), exact_normal
    context = atlas_space_context(atlas)
    middle_um = [
        (context.shape[axis] - 1) / 2.0 * context.resolution_um[axis] for axis in (0, 1, 2)
    ]
    centre = sum(exact_normal[axis] * middle_um[axis] for axis in (row_axis, col_axis))
    along_um = (float(exact_normal @ matrix[:, 2]) - centre) / exact_normal[normal_axis]
    return SlicePlane(along_um / 1000.0, pitch, yaw), exact_normal
