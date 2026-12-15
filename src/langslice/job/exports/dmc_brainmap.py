"""A job's linear registrations as a DMC-BrainMap project.

DMC-BrainMap (napari-dmc-brainmap, written against 0.2.0b2) keeps a
section's registration in its SHARPy-track step: one ``registration.json``
per channel folder, ``<animal>/sharpy_track/<channel>/registration.json``,
beside the section images resized to the atlas plane's voxel grid
(``X`` x ``Y``). Per section, keyed by the image's place in the folder's
natural-sorted ``*.tif`` listing:

- ``atlasLocation``: ``[x_angle_deg, y_angle_deg, z_mm]``, the cutting
  plane. ``z_mm`` is millimetres from DMC's bregma voxel along the plane's
  normal axis, positive towards index 0 (``round(-z_mm / res) + bregma``
  is the plane's centre voxel). The plane is a SHEAR of the volume, not a
  rotation: the depth voxel at atlas-plane pixel ``(x, y)`` is
  ``int(z + ys * (y - Y/2) / (Y/2) + xs * (x - X/2) / (X/2 - 1))`` with
  the whole-voxel shifts ``xs = int(tan(x_angle) * X/2)`` and
  ``ys = int(tan(y_angle) * Y/2)`` (``SliceHandle.get_z_plane``).
- ``atlasDots`` / ``sampleDots``: at least five ``[x, y]`` point pairs on
  the atlas plane and on the resized image, from which DMC fits one
  projective transform (``fitGeoTrans``); an atlas point ``(x, y)`` is the
  voxel ``(int(x), int(y))``.
- ``imgName``: the image's filename.

A cell measured on an image of ``W`` x ``H`` pixels at ``(c, r)`` (pixel
centres at integers) is read by DMC at ``ceil(c * (X - 1) / (W - 1))`` on the
resized image (``results_creator._scale_positions``).

:func:`dmc_placement` writes a section's linear map (``registration.json``'s
``pixel_to_atlas_um``) in these terms. LangSlice's plane is exact; DMC's
holds it to whole voxels: its depth is a whole-voxel centre plus whole-voxel
shifts, and every index is truncated. The pairs reproduce the in-plane
map exactly (an affine is a projective transform), each placed half a voxel
(and half a resized pixel) on, so DMC's truncations land on average where
LangSlice's nearest voxel is. The shifts are the nearest whole voxels to
LangSlice's slopes, the centre voxel the one that agrees best with
LangSlice's depth over the section. DMC holds no deformation.

:class:`DmcBrainmap` is the exporter: from the stack as it stands, under
``exports/dmc_brainmap/<animal>/`` (``<animal>`` the image folder's name,
which DMC-BrainMap reads as the animal id):

- ``params.json``: the atlas and its section frame as DMC's params widget
  writes them;
- ``sharpy_track/<channel>/<name>_downsampled.tif``: each section image,
  8-bit gray, resized to the atlas plane (``<name>`` the section folder's
  name);
- ``sharpy_track/<channel>/registration.json``: each placed section's plane
  and point pairs (:func:`dmc_placement`);
- ``langslice_export.json``: what was written, the sections left
  unregistered and why, and the sections whose deformation was left out.

DMC-BrainMap holds a linear registration only, so a section's deformation
is never written: it is listed under ``warps_left_out``.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import tifffile
from PIL import Image

import langslice
from langslice.core.maps.section_maps import placement_problem, section_frame
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.core.sections.images import image_plane
from langslice.core.space import atlas_space_context
from langslice.job.exports.exporter import Placed, Written, applied_deformation
from langslice.job.folder.layout import section_dirname
from langslice.runtime.files import write_json_atomic

if TYPE_CHECKING:
    from langslice.core.stack.section import Section
    from langslice.core.stack.stack import Stack
    from langslice.core.workspace import Workspace

logger = logging.getLogger(__name__)

DMC_CHANNELS = ("dapi", "green", "n3", "cy3", "cy5")
DMC_BREGMA: dict[str, tuple[int, int, int]] = {
    "allen_mouse_10um": (540, 0, 570),
    "whs_sd_rat_39um": (371, 72, 266),
    "azba_zfish_4um": (360, 0, 335),
}
DMC_AXES = frozenset({"ap", "si", "rl"})
MIN_PAIRS = 5
PAIR_GRIDS = (5, 9, 17)
DEPTH_GRID = 33
DECIMALS = 4
ANGLE_MARGIN = 0.01

_AXIS_NAMES: dict[str, str] = {
    "a": "ap",
    "p": "pa",
    "s": "si",
    "i": "is",
    "r": "rl",
    "l": "lr",
}
_NORMAL_AXIS: dict[str, str] = {
    "coronal": "ap",
    "horizontal": "si",
    "sagittal": "rl",
}


@dataclass(frozen=True)
class DmcAxis:
    """One axis of DMC's section frame, as its ``xyz_dict`` holds it."""

    name: str
    index: int
    size: int
    resolution_um: float


@dataclass(frozen=True)
class DmcFrame:
    """DMC's frame of an atlas cut in one plane.

    ``x`` is the columns and ``y`` the rows of its atlas plane, ``z`` the
    plane's normal (``utils/atlas_utils.get_xyz``); ``bregma`` its bregma
    voxel.
    """

    atlas: str
    plane: str
    x: DmcAxis
    y: DmcAxis
    z: DmcAxis
    bregma: tuple[int, int, int]

    @property
    def z_bregma(self) -> int:
        """The bregma voxel along the plane's normal axis."""
        return self.bregma[self.z.index]


def dmc_frame(
    atlas: str,
    orientation: str,
    shape: Sequence[int],
    resolution_um: Sequence[float],
    plane: str,
) -> DmcFrame:
    """Build DMC's frame of an atlas cut in *plane*, as DMC builds it.

    Parameters
    ----------
    atlas
        The BrainGlobe atlas name DMC opens the atlas by.
    orientation
        The atlas's BrainGlobe origin string, such as ``asr``.
    shape
        The atlas volume's shape in its own axis order.
    resolution_um
        The voxel size of each axis, in micrometres.
    plane : {"coronal", "horizontal", "sagittal"}
        The cutting plane.

    Returns
    -------
    DmcFrame
        The axes and the bregma voxel DMC uses for this atlas and plane.

    Raises
    ------
    ValueError
        When the atlas's axes are not ones DMC names (``ap``, ``si``, ``rl``).
    """
    names = tuple(_AXIS_NAMES[letter] for letter in orientation)
    if frozenset(names) != DMC_AXES:
        raise ValueError(
            f"DMC-BrainMap reads only atlases whose axes run ap, si and rl; "
            f"{atlas} has {', '.join(names)}"
        )

    normal = names.index(_NORMAL_AXIS[plane])
    rows, cols = (i for i in range(3) if i != normal)
    axes = [DmcAxis(names[i], i, int(shape[i]), float(resolution_um[i])) for i in range(3)]
    return DmcFrame(
        atlas=atlas,
        plane=plane,
        x=axes[cols],
        y=axes[rows],
        z=axes[normal],
        bregma=dmc_bregma(atlas, names, shape),
    )


def dmc_bregma(atlas: str, names: Sequence[str], shape: Sequence[int]) -> tuple[int, int, int]:
    """Give the bregma voxel DMC uses for an atlas.

    Parameters
    ----------
    atlas
        The BrainGlobe atlas name.
    names
        The atlas's axis names in its own order (``ap``, ``si``, ``rl``).
    shape
        The atlas volume's shape in its own axis order.

    Returns
    -------
    tuple of int
        DMC's table entry, else its estimate: half the volume along the
        two axes other than ``si`` and 0 along ``si``.
    """
    if atlas in DMC_BREGMA:
        return DMC_BREGMA[atlas]
    vertical = list(names).index("si")
    halves = [int(int(size) / 2) for size in shape]
    halves[vertical] = 0
    return halves[0], halves[1], halves[2]


@dataclass(frozen=True)
class DmcPlacement:
    """One section's registration in DMC's terms.

    ``atlas_dots`` and ``sample_dots`` are ``[x, y]`` pairs on the atlas
    plane and on the image resized to it; ``x_shift`` and ``y_shift`` are
    the whole-voxel shifts the angles give DMC, ``z_voxel`` the plane's
    centre voxel.
    """

    x_angle_deg: float
    y_angle_deg: float
    z_mm: float
    z_voxel: int
    x_shift: int
    y_shift: int
    atlas_dots: list[list[float]]
    sample_dots: list[list[float]]

    def location(self) -> list[float]:
        """Give ``atlasLocation``'s entry.

        Returns
        -------
        list of float
            ``[x_angle_deg, y_angle_deg, z_mm]``.
        """
        return [self.x_angle_deg, self.y_angle_deg, self.z_mm]


def dmc_placement(
    pixel_to_atlas_um: np.ndarray,
    file_size: tuple[int, int],
    frame: DmcFrame,
) -> DmcPlacement:
    """Write a section's linear map as DMC's plane and point pairs.

    Parameters
    ----------
    pixel_to_atlas_um : array, shape (3, 3)
        The image file's pixel ``[row, col, 1]`` (centres at integers) to
        BrainGlobe atlas micrometres in the atlas's axis order.
    file_size
        The image file's ``(width, height)`` in pixels.
    frame
        DMC's frame of the atlas and plane (:func:`dmc_frame`).

    Returns
    -------
    DmcPlacement
        The angles, depth and pairs DMC reads.

    Raises
    ------
    ValueError
        When the section's plane contains the normal axis, when fewer than
        five pairs fall on the atlas plane, or when the plane leaves the
        atlas volume somewhere on DMC's atlas plane (DMC refuses that
        section).
    """
    width, height = int(file_size[0]), int(file_size[1])
    size_x, size_y = frame.x.size, frame.y.size
    voxels = _voxel_map(pixel_to_atlas_um, frame)

    in_plane = voxels[:2, :2]
    if abs(cast("float", np.linalg.det(in_plane))) < 1e-9:
        raise ValueError("the section's plane contains the atlas plane's normal")
    slopes = cast("np.ndarray", voxels[2, :2] @ np.linalg.inv(in_plane))
    slope_x, slope_y = cast("list[float]", slopes.tolist())
    x_shift = int(round(slope_x * (size_x / 2 - 1)))
    y_shift = int(round(slope_y * size_y / 2))
    x_angle = _shift_angle(x_shift, size_x)
    y_angle = _shift_angle(y_shift, size_y)

    depth_x, depth_y, depth = _points(voxels, width, height, DEPTH_GRID, frame)
    if depth.size == 0:
        raise ValueError("the section does not reach DMC's atlas plane")
    z_voxel = _best_centre(depth_x, depth_y, depth, x_shift, y_shift, frame)
    _check_inside(z_voxel, x_shift, y_shift, frame)

    atlas_dots, sample_dots = _pairs(voxels, width, height, frame)
    return DmcPlacement(
        x_angle_deg=x_angle,
        y_angle_deg=y_angle,
        z_mm=_z_mm(z_voxel, frame),
        z_voxel=z_voxel,
        x_shift=x_shift,
        y_shift=y_shift,
        atlas_dots=atlas_dots,
        sample_dots=sample_dots,
    )


def _voxel_map(pixel_to_atlas_um: np.ndarray, frame: DmcFrame) -> np.ndarray:
    """Map file pixels ``[col, row, 1]`` to DMC's voxels (3x3).

    The continuous voxel coordinates (centres at integers) along DMC's x, y
    and z.
    """
    matrix = np.asarray(pixel_to_atlas_um, dtype=np.float64)
    atlas_rows = cast("list[list[float]]", matrix.tolist())
    rows: list[list[float]] = []
    for axis in (frame.x, frame.y, frame.z):
        per_um = [value / axis.resolution_um for value in atlas_rows[axis.index]]
        rows.append([per_um[1], per_um[0], per_um[2]])
    return np.asarray(rows, dtype=np.float64)


def _project(voxels: np.ndarray, cols: np.ndarray, rows: np.ndarray) -> list[np.ndarray]:
    """Map file pixels to DMC's continuous voxel x, y and depth."""
    points = np.stack([cols, rows, np.ones(cols.size)])
    return cast("list[np.ndarray]", list(voxels @ points))


def _shift_angle(shift: int, size: int) -> float:
    """Give the angle whose ``int(tan(angle) * size / 2)`` is *shift*.

    Its tangent puts the shift just past the whole voxel
    (``ANGLE_MARGIN``), so truncation never lands short and the angle reads
    as the slope it stands for.
    """
    if shift == 0:
        return 0.0
    target = shift + math.copysign(ANGLE_MARGIN, shift)
    angle = round(math.degrees(math.atan(target / (size / 2))), 6)
    assert int(math.tan(math.radians(angle)) * (size / 2)) == shift
    return angle


def dmc_depth(
    z_voxel: int,
    x_shift: int,
    y_shift: int,
    frame: DmcFrame,
    xy: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Give DMC's plane depth at atlas-plane pixels, before truncation.

    Parameters
    ----------
    z_voxel
        The plane's centre voxel along the normal axis.
    x_shift, y_shift
        The whole-voxel shifts DMC's angles give.
    frame
        DMC's frame of the atlas and plane.
    xy
        The atlas-plane pixels ``(x, y)``, whole numbers, as arrays.

    Returns
    -------
    numpy.ndarray
        The depth, in voxels, computed as ``SliceHandle.get_z_plane`` does.
    """
    grid_x, grid_y = xy
    if x_shift == 0 and y_shift == 0:
        return np.full(np.shape(grid_x), float(z_voxel))
    size_x, size_y = frame.x.size, frame.y.size
    right = (float(x_shift), 0.0, size_x - 1 - size_x / 2)
    top = (float(-y_shift), -size_y / 2, 0.0)
    normal_z = right[1] * top[2] - right[2] * top[1]
    normal_y = right[2] * top[0] - right[0] * top[2]
    normal_x = right[0] * top[1] - right[1] * top[0]
    across = -normal_y * (grid_y - size_y / 2) - normal_x * (grid_x - size_x / 2)
    return across / normal_z + z_voxel


def _points(
    voxels: np.ndarray, width: int, height: int, n: int, frame: DmcFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample the file on an n x n grid of pixels on DMC's atlas plane.

    Returns the continuous voxel x, y and depth of each pixel that maps onto
    the plane.
    """
    cols, rows = np.meshgrid(np.linspace(0.0, width - 1.0, n), np.linspace(0.0, height - 1.0, n))
    x, y, z = _project(voxels, cols.ravel(), rows.ravel())
    inside = _on_plane(x + 0.5, y + 0.5, frame)
    return x[inside], y[inside], z[inside]


def _on_plane(x: np.ndarray, y: np.ndarray, frame: DmcFrame) -> np.ndarray:
    """Mark the DMC coordinates on its atlas plane (its own check)."""
    inside_x = (x >= 0) & (x <= frame.x.size - 1)
    return inside_x & (y >= 0) & (y <= frame.y.size - 1)


def _best_centre(
    x: np.ndarray,
    y: np.ndarray,
    depth: np.ndarray,
    x_shift: int,
    y_shift: int,
    frame: DmcFrame,
) -> int:
    """Choose the centre voxel whose DMC depths best match *depth*."""
    grid = (np.floor(x + 0.5), np.floor(y + 0.5))
    tilt = dmc_depth(0, x_shift, y_shift, frame, grid)
    middle = int(round(float(np.mean(depth - tilt))))
    candidates = range(middle - 2, middle + 3)
    errors = [
        float(np.mean(np.abs(np.trunc(dmc_depth(z, x_shift, y_shift, frame, grid)) - depth)))
        for z in candidates
    ]
    return candidates[int(np.argmin(errors))]


def _check_inside(z_voxel: int, x_shift: int, y_shift: int, frame: DmcFrame) -> None:
    """Refuse a plane DMC refuses.

    That is a plane whose depth leaves the volume anywhere on DMC's atlas
    plane (the depth is linear, so at a corner).
    """
    corners_x = np.array([0.0, frame.x.size - 1.0, 0.0, frame.x.size - 1.0])
    corners_y = np.array([0.0, 0.0, frame.y.size - 1.0, frame.y.size - 1.0])
    depth = dmc_depth(z_voxel, x_shift, y_shift, frame, (corners_x, corners_y))
    if np.any(depth < 0) or np.any(depth >= frame.z.size):
        raise ValueError(
            "at its cutting angles the plane leaves the atlas volume at a "
            "corner of DMC-BrainMap's atlas plane, which DMC-BrainMap refuses"
        )


def _pairs(
    voxels: np.ndarray, width: int, height: int, frame: DmcFrame
) -> tuple[list[list[float]], list[list[float]]]:
    """Give point pairs (atlas plane, resized image) of the linear map.

    The pairs lie on the first grid of :data:`PAIR_GRIDS` that puts enough
    of them on the atlas plane.
    """
    size_x, size_y = frame.x.size, frame.y.size
    scale_x = (size_x - 1) / max(width - 1, 1)
    scale_y = (size_y - 1) / max(height - 1, 1)
    for n in PAIR_GRIDS:
        cols, rows = np.meshgrid(
            np.linspace(0.0, width - 1.0, n), np.linspace(0.0, height - 1.0, n)
        )
        cols, rows = cols.ravel(), rows.ravel()
        x, y, _depth = _project(voxels, cols, rows)
        inside = _on_plane(x + 0.5, y + 0.5, frame)
        if np.count_nonzero(inside) < MIN_PAIRS or not _spread(cols[inside], rows[inside]):
            continue
        atlas = np.stack([x[inside] + 0.5, y[inside] + 0.5], axis=1)
        sample = np.stack(
            [cols[inside] * scale_x + 0.5, rows[inside] * scale_y + 0.5],
            axis=1,
        )
        return (
            np.round(atlas, DECIMALS).tolist(),
            np.round(sample, DECIMALS).tolist(),
        )
    raise ValueError(
        f"fewer than {MIN_PAIRS} points of the section fall on DMC-BrainMap's atlas plane"
    )


def _spread(cols: np.ndarray, rows: np.ndarray) -> bool:
    """Check that points span an area (not all on one line)."""
    points = np.stack([cols, rows, np.ones(cols.size)], axis=1)
    return cast("int", np.linalg.matrix_rank(points)) == 3


def _z_mm(z_voxel: int, frame: DmcFrame) -> float:
    """``atlasLocation``'s ``z_mm`` for a centre voxel, as DMC writes it."""
    resolution = frame.z.resolution_um
    millimetres = (frame.z_bregma - z_voxel) * resolution / 1000.0
    value = round(millimetres, dmc_decimals(resolution))
    return 0.0 if value == 0 else value


def dmc_decimals(resolution_um: float) -> int:
    """Give the decimals DMC writes a millimetre position with.

    Parameters
    ----------
    resolution_um
        The voxel size along the plane's normal axis, in micrometres.

    Returns
    -------
    int
        The fewest decimals (two at least) within 1% of one voxel
        (``utils/atlas_utils.get_decimal``).
    """
    step = resolution_um / 1000.0
    decimals = 2
    while abs(round(step, decimals) - step) >= 0.01 * step:
        decimals += 1
    return decimals


def natural_key(name: str) -> tuple[str | int, ...]:
    """Give a filename's natural sort key, as ``natsort.natsorted`` orders.

    Parameters
    ----------
    name
        The filename to sort.

    Returns
    -------
    tuple
        The text and the runs of digits in turn, text first (empty when the
        name starts with a digit), the digits as numbers.
    """
    key: list[str | int] = []
    for i, part in enumerate(re.split(r"(\d+)", name)):
        if i % 2:
            key.append(int(part))
        else:
            key.append(part)
    return tuple(key)


DMC_FOLDER = "dmc_brainmap"
EXPORT_RECORD = "langslice_export.json"
IMAGE_SUFFIX = "_downsampled.tif"
LINEAR_ONLY_NOTE = (
    "DMC-BrainMap holds a linear registration only. Each section is "
    "written with its linear placement (position, cutting angles, in-plane "
    "affine); a deformation (a warp) applied in LangSlice is left out, so "
    "the atlas regions DMC-BrainMap assigns on the sections listed under "
    "warps_left_out differ from LangSlice's own maps."
)


@dataclass(frozen=True)
class _Row:
    """One section's image file and registration."""

    section: str
    filename: str
    image: np.ndarray | None
    placement: DmcPlacement | None
    reason: str | None


def _warped(state: Stack) -> list[str]:
    """List the sections that hold an applied deformation."""
    return [
        section.id
        for section in state.in_order()
        if applied_deformation(state, section) is not None
    ]


def _frame(state: Stack, workspace: Workspace) -> DmcFrame:
    """Give DMC's frame of the job's atlas and plane.

    ``BAD_ARGUMENT`` when DMC cannot read the atlas.
    """
    context = atlas_space_context(cast("object", workspace.atlas))
    try:
        return dmc_frame(
            context.atlas_name,
            context.orientation,
            context.shape,
            context.resolution_um,
            state.plane,
        )
    except ValueError as error:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, str(error)) from error


def _row(
    state: Stack,
    workspace: Workspace,
    section: Section,
    frame: DmcFrame,
    section_image: str,
) -> _Row:
    """Read a section's resized image and registration, or why it has none."""
    siblings = [other.id for other in state.slices]
    filename = section_dirname(section.id, siblings) + IMAGE_SUFFIX
    try:
        plane = image_plane(workspace, section, section_image)
    except (OSError, ValueError) as error:
        reason = f"image not written: {error}"
        return _Row(section.id, filename, None, None, reason)
    resized = Image.fromarray(plane).resize((frame.x.size, frame.y.size), Image.Resampling.BILINEAR)
    image = np.asarray(resized, dtype=np.uint8)

    problem = placement_problem(state, section)
    if problem is not None:
        return _Row(section.id, filename, image, None, problem)
    try:
        linear = section_frame(state, workspace, section)
        placement = dmc_placement(linear.pixel_to_atlas_um(), linear.file_size, frame)
    except (OSError, ValueError) as error:
        return _Row(section.id, filename, image, None, str(error))
    return _Row(section.id, filename, image, placement, None)


def _remove_stale_images(channel_folder: Path, names: set[str]) -> None:
    """Remove the images an earlier export left that this one does not write.

    DMC numbers a section by its place among the folder's images.
    """
    for path in channel_folder.glob("*.tif"):
        if path.name not in names:
            path.unlink()


def _write_registration(path: Path, rows: list[_Row], names: list[str]) -> None:
    """Write SHARPy-track's ``registration.json``.

    Every image is named, and each placed section has its plane and pairs,
    keyed by the image's place in the folder.
    """
    location: dict[str, list[float]] = {}
    atlas_dots: dict[str, list[list[float]]] = {}
    sample_dots: dict[str, list[list[float]]] = {}
    image_names: dict[str, str] = {}
    for row in rows:
        if row.image is None:
            continue
        key = str(names.index(row.filename))
        image_names[key] = row.filename
        if row.placement is None:
            continue
        location[key] = row.placement.location()
        atlas_dots[key] = row.placement.atlas_dots
        sample_dots[key] = row.placement.sample_dots
    document = {
        "atlasLocation": location,
        "atlasDots": atlas_dots,
        "sampleDots": sample_dots,
        "imgName": image_names,
    }
    write_json_atomic(str(path), document, indent=None)


def _write_params(path: Path, frame: DmcFrame, animal: str, channel: str) -> None:
    """Write DMC's ``params.json``: the animal, channel and atlas frame."""
    xyz = {
        key: [axis.name, axis.size, axis.resolution_um]
        for key, axis in (("x", frame.x), ("y", frame.y), ("z", frame.z))
    }
    document = {
        "general": {"animal_id": animal, "chans_imaged": [channel]},
        "atlas_info": {
            "atlas": frame.atlas,
            "orientation": frame.plane,
            "resolution": [frame.x.size, frame.y.size],
            "xyz_dict": xyz,
        },
    }
    write_json_atomic(str(path), document)


@dataclass(frozen=True)
class DmcBrainmap:
    """The DMC-BrainMap animal folder (see the module text).

    Attributes
    ----------
    channel : {"dapi", "green", "n3", "cy3", "cy5"}
        The channel folder DMC-BrainMap reads the registration from
        (``sharpy_track/<channel>/``).
    section_image
        The section image written for each section: ``preprocessed`` (the
        image LangSlice registered on), a raw channel's name or a made
        image's.
    """

    name: str = "dmc_brainmap"
    label: str = "DMC-BrainMap (folder)"
    about: str = "An animal folder DMC-BrainMap reads, each section with its registration."
    menu: bool = True
    slow: str = ""
    channel: str = "dapi"
    section_image: str = "preprocessed"

    def write(self, placed: Placed, out: Path) -> Written:
        """Write the animal folder under *out*. ``BAD_ARGUMENT`` for a
        channel DMC-BrainMap does not offer, or an atlas whose axes it
        cannot read."""
        if self.channel not in DMC_CHANNELS:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                f"channel {self.channel!r} is not a DMC-BrainMap channel; "
                f"use one of {', '.join(DMC_CHANNELS)}",
            )
        started = time.perf_counter()
        state, workspace = placed.state, placed.workspace
        frame = _frame(state, workspace)
        animal = Path(state.image_folder).name or "animal"
        folder = out / DMC_FOLDER / animal
        channel_folder = folder / "sharpy_track" / self.channel
        logger.info("Writing %d sections for DMC-BrainMap", len(state.slices))
        rows = [
            _row(state, workspace, section, frame, self.section_image)
            for section in state.in_order()
        ]
        names = sorted([row.filename for row in rows if row.image is not None], key=natural_key)
        files = [
            folder / "params.json",
            *(channel_folder / name for name in names),
            channel_folder / "registration.json",
            folder / EXPORT_RECORD,
        ]
        registered = [row.section for row in rows if row.placement is not None]
        skipped = [{"id": row.section, "reason": row.reason} for row in rows if row.reason]
        facts = {
            "warps_left_out": _warped(state),
            "channel": self.channel,
            "section_image": self.section_image,
        }
        if placed.persist:
            channel_folder.mkdir(parents=True, exist_ok=True)
            _remove_stale_images(channel_folder, set(names))
            for row in rows:
                if row.image is not None:
                    tifffile.imwrite(channel_folder / row.filename, row.image)
            _write_registration(channel_folder / "registration.json", rows, names)
            _write_params(folder / "params.json", frame, folder.name, self.channel)
            _write_record(folder / EXPORT_RECORD, placed, facts, rows)
        return Written(
            path=str(folder),
            message=f"{len(registered)} sections",
            files=[(str(path), "dmc_brainmap") for path in files],
            sections=registered,
            skipped=skipped,
            written=placed.persist,
            seconds=time.perf_counter() - started,
            facts=facts,
        )


def _write_record(path: Path, placed: Placed, facts: dict[str, Any], rows: list[_Row]) -> None:
    """Write ``langslice_export.json``: what the export holds and left out."""
    sections = [
        {
            "section": row.section,
            "file": row.filename,
            "registered": row.placement is not None,
        }
        for row in rows
        if row.image is not None
    ]
    document = {
        "written_by": f"LangSlice {langslice.__version__}",
        "job_folder": str(placed.job.layout.folder),
        "linear_only": True,
        "note": LINEAR_ONLY_NOTE,
        "warps_left_out": facts["warps_left_out"],
        "channel": facts["channel"],
        "section_image": facts["section_image"],
        "sections": sections,
        "not_registered": [
            {"section": row.section, "reason": row.reason or ""}
            for row in rows
            if row.reason is not None
        ],
    }
    write_json_atomic(str(path), document)
