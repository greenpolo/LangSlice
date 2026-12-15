"""A job's registrations as QUINT JSON (QuickNII / VisuAlign), and back.

The QUINT anchoring vector ``[ox, oy, oz, ux, uy, uz, vx, vy, vz]`` defines
how a 2-D section image maps into a 3-D atlas reference volume:

    atlas_point = o + u * (px / W) + v * (py / H)

where ``(px, py)`` are pixel coordinates in the section image of size ``W x H``,
``o`` is the top-left corner in atlas voxel space, and ``u`` / ``v`` are
direction vectors pointing toward the top-right and bottom-left corners.

:func:`job_export` writes it from each section's exact pixel -> atlas map
(``registration.json``'s ``pixel_to_atlas_um``), so any plane and cutting angle
is represented; :mod:`langslice.job.imports.readers` reads it back through the
inverses here.

QuickNII and VisuAlign make ``u`` and ``v`` perpendicular when they read a
file, and Nutil and PyNutil use them as written, so a sheared anchoring means
different placements in different programs. The export therefore writes the
nearest perpendicular anchoring (:func:`perpendicular_anchoring`), which every
reader takes as written, and ``visualign.json`` carries the shear it drops in
its markers, with the deformation (:func:`markers_on_anchoring`).

The section images the files name. QuickNII and VisuAlign open the images a
QUINT file names from the folder that holds the file, and read PNG and JPEG
only; Nutil and PyNutil pair a segmentation with a section by the ``_sNNN``
number in its filename (Nutil finds the ``_sNNN`` text in the entry's
filename, PyNutil compares the number with the entry's ``nr``). So the export
writes, beside ``quicknii.json`` and ``visualign.json``, one PNG per section
named with its number, and the files name those copies:

- the number (``nr``): the ``_sNNN`` number in each section's filename when
  every section of the stack has exactly one and no two share it (the
  QuickNII and DeepSlice convention), else the section's place in the
  stack, from 1 (:func:`section_numbers`); both are the stack's, so a
  section keeps its number whichever sections an export leaves out;
- the copy: ``<stem>_sNNN.png``, NNN zero-padded to three digits, or
  ``<stem>.png`` when the stem already carries that number
  (:func:`copy_filename`);
- the pixels: the section's ``preprocessed`` image (the 8-bit gray image
  every picture draws when it names none, so what the agent looked at) at
  the working copy's size, in the file's own orientation. The files keep
  the image file's ``width`` and ``height``: QuickNII and VisuAlign scale an
  image to them, and the anchoring and markers are fractions of them.

:class:`Quint` is the exporter: both files and the images, from the stack as
it stands; a section whose frame, deformation or image cannot be read is
left out and logged.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
from PIL import Image

from langslice import __version__
from langslice.core.atlas.images import AUGMENTED_AP_OFFSET_MM, AUGMENTED_ATLAS
from langslice.core.maps.section_maps import (
    marker_grid,
    placed_sections,
    residual_markers,
    section_frame,
)
from langslice.core.sections.images import PREPROCESSED, image_plane
from langslice.job.exports.exporter import Placed, Written, nothing_placed
from langslice.runtime.files import atomic_file, write_json_atomic

if TYPE_CHECKING:
    from langslice.core.stack.stack import Stack

logger = logging.getLogger(__name__)

_KNOWN_TARGETS: dict[str, str] = {
    "allen_mouse_25um": "ABA_Mouse_CCFv3_2017_25um.cutlas",
    "allen_mouse_10um": "ABA_Mouse_CCFv3_2017_25um.cutlas",
    "allen_mouse_50um": "ABA_Mouse_CCFv3_2017_25um.cutlas",
    "allen_mouse_100um": "ABA_Mouse_CCFv3_2017_25um.cutlas",
    "whs_sd_rat_39um": "WHS_Rat_v4_39um.cutlas",
    AUGMENTED_ATLAS: "ABA_Mouse_CCFv3_2017_25um.cutlas",
    "kim_unified_25um": "Kim_UnifiedMouse_v1_25um.cutlas",
}
_TARGET_RESOLUTION_UM: dict[str, float] = {
    "ABA_Mouse_CCFv3_2017_25um.cutlas": 25.0,
}


_CCFV3_25UM_SHAPE = (528, 320, 456)


def _on_allen_grid(atlas: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
    """For the augmented atlas, the Allen 25 um atlas record and the shift
    (atlas micrometres) from the job's coordinates to the Allen volume's:
    the front extension is cut off. Any other atlas: itself, no shift."""
    shift = np.zeros(3)
    if atlas.get("name") != AUGMENTED_ATLAS:
        return atlas, shift
    orientation = str(atlas["orientation"])
    if orientation != "asr":
        raise ValueError(f"{AUGMENTED_ATLAS}: expected orientation asr, got {orientation}")
    shift[0] = AUGMENTED_AP_OFFSET_MM * 1000.0
    return {**atlas, "name": "allen_mouse_25um", "shape": list(_CCFV3_25UM_SHAPE)}, shift


@dataclass
class AnchoringVector:
    """Nine-element anchoring vector used by QuickNII / VisuAlign / Nutil."""

    ox: float
    oy: float
    oz: float
    ux: float
    uy: float
    uz: float
    vx: float
    vy: float
    vz: float

    def to_list(self) -> list[float]:
        return [
            self.ox,
            self.oy,
            self.oz,
            self.ux,
            self.uy,
            self.uz,
            self.vx,
            self.vy,
            self.vz,
        ]


@dataclass
class SliceExport:
    """Single slice entry in a QUINT JSON."""

    filename: str
    anchoring: AnchoringVector
    width: int
    height: int
    nr: int = 1
    markers: list[Any] = field(default_factory=list)


@dataclass
class QUINTExport:
    """Top-level QUINT / ABBA JSON structure."""

    target: str
    slices: list[SliceExport]
    name: str = ""
    aligner: str = f"langslice_{__version__}"


def _resolve_target(atlas_name: str) -> str:
    """Map a BrainGlobe atlas name to a ``.cutlas`` target identifier."""
    if atlas_name in _KNOWN_TARGETS:
        return _KNOWN_TARGETS[atlas_name]
    return f"{atlas_name}.cutlas"


def to_target_grid(
    anchoring: AnchoringVector, atlas_name: str, resolution_um: Sequence[float]
) -> AnchoringVector:
    """*anchoring*, in the voxel space of the atlas *atlas_name* (voxels of
    *resolution_um*), in its QuickNII target's voxel space."""
    target = _TARGET_RESOLUTION_UM.get(_resolve_target(atlas_name))
    sizes = {float(value) for value in resolution_um}
    if target is None or sizes == {target}:
        return anchoring
    if len(sizes) != 1:
        raise ValueError(f"{atlas_name}: anisotropic voxels cannot be exported to its target")
    factor = sizes.pop() / target
    return AnchoringVector(*(round(float(value) * factor, 6) for value in anchoring.to_list()))


def export_to_dict(export: QUINTExport) -> dict[str, Any]:
    """Serialise a :class:`QUINTExport` to a JSON-ready dict."""
    return {
        "name": export.name,
        "target": export.target,
        "aligner": export.aligner,
        "slices": [
            {
                "filename": s.filename,
                "anchoring": s.anchoring.to_list(),
                "height": s.height,
                "width": s.width,
                "nr": s.nr,
                "markers": s.markers,
            }
            for s in export.slices
        ],
    }


QUICKNII_ORIGIN = "lpi"
VOXEL_EDGE_TO_CENTRE = 0.5

_AXIS_OF_LETTER = {"a": "ap", "p": "ap", "s": "dv", "i": "dv", "l": "ml", "r": "ml"}


def _quicknii_spaces(atlas: dict[str, Any]) -> tuple[Any, Any]:
    from brainglobe_space import AnatomicalSpace

    orientation = str(atlas["orientation"])
    shape = [int(v) for v in atlas["shape"]]
    index = {_AXIS_OF_LETTER[letter]: axis for axis, letter in enumerate(orientation)}
    quicknii_shape = tuple(shape[index[name]] for name in ("ml", "ap", "dv"))
    return (
        AnatomicalSpace(orientation, shape=tuple(shape)),
        AnatomicalSpace(QUICKNII_ORIGIN, shape=quicknii_shape),
    )


def atlas_um_to_quicknii_points(points_um: Any, atlas: dict[str, Any]) -> np.ndarray:
    """BrainGlobe atlas micrometres (``(n, 3)``, the atlas's axis order) as
    QuickNII voxel coordinates (x ML, y AP, z DV, voxel edges). *atlas* is
    ``registration.json``'s atlas record (orientation, shape, resolution_um)."""
    atlas, shift = _on_allen_grid(atlas)
    bg_space, quicknii_space = _quicknii_spaces(atlas)
    resolution = np.asarray(atlas["resolution_um"], dtype=np.float64)
    edges = (np.asarray(points_um, dtype=np.float64).reshape(-1, 3) - shift) / resolution
    edges = edges + VOXEL_EDGE_TO_CENTRE
    return np.asarray(bg_space.map_points_to(quicknii_space, edges), dtype=np.float64)


def quicknii_points_to_atlas_um(points: Any, atlas: dict[str, Any]) -> np.ndarray:
    """The inverse of :func:`atlas_um_to_quicknii_points`: QuickNII voxel
    coordinates (``(n, 3)``: x ML, y AP, z DV, voxel edges, on the atlas's
    own grid) as BrainGlobe atlas micrometres in the atlas's axis order.
    For the augmented atlas the anchoring is on the Allen grid and the
    micrometres are the augmented atlas's (0.35 mm further from the front)."""
    atlas, shift = _on_allen_grid(atlas)
    bg_space, quicknii_space = _quicknii_spaces(atlas)
    forward = np.asarray(bg_space.transformation_matrix_to(quicknii_space), dtype=np.float64)
    values = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    homogeneous = np.column_stack([values, np.ones(len(values))])
    edges = (np.linalg.inv(forward) @ homogeneous.T).T[:, :3]
    resolution = np.asarray(atlas["resolution_um"], dtype=np.float64)
    return (edges - VOXEL_EDGE_TO_CENTRE) * resolution + shift


def quicknii_target(atlas_name: str) -> str:
    """The QuickNII ``.cutlas`` target a BrainGlobe atlas is exported to."""
    return _resolve_target(atlas_name)


def from_target_grid(
    anchoring: Sequence[float], atlas_name: str, resolution_um: Sequence[float]
) -> list[float]:
    """The inverse of :func:`to_target_grid`: nine anchoring numbers in the
    QuickNII target's voxel space, in the voxel space of the BrainGlobe atlas
    *atlas_name* (voxels of *resolution_um*). Not rounded."""
    target = _TARGET_RESOLUTION_UM.get(_resolve_target(atlas_name))
    sizes = {float(value) for value in resolution_um}
    values = [float(value) for value in anchoring]
    if target is None or sizes == {target}:
        return values
    if len(sizes) != 1:
        raise ValueError(f"{atlas_name}: anisotropic voxels cannot be read from its target")
    factor = target / sizes.pop()
    return [value * factor for value in values]


def anchoring_from_pixel_map(
    pixel_to_atlas_um: Any,
    width: int,
    height: int,
    atlas: dict[str, Any],
) -> AnchoringVector:
    """The QuickNII anchoring of an image of *width* x *height* pixels whose
    pixel ``[row, col, 1]`` (centres at integers) maps to atlas micrometres
    by the 3x3 *pixel_to_atlas_um*. QuickNII measures the image from its
    top-left CORNER as fractions of width and height: ``atlas = o + u * x/W +
    v * y/H``."""
    matrix = np.asarray(pixel_to_atlas_um, dtype=np.float64)
    corner = matrix @ np.array([-0.5, -0.5, 1.0])
    right = corner + matrix[:, 1] * float(width)
    down = corner + matrix[:, 0] * float(height)
    o, top_right, bottom_left = atlas_um_to_quicknii_points(np.stack([corner, right, down]), atlas)
    u, v = top_right - o, bottom_left - o
    return AnchoringVector(*(round(float(value), 6) for value in (*o, *u, *v)))


SHEAR_TOLERANCE_PX = 0.01
SHEAR_MARKER_DIVISIONS = 2


def perpendicular_anchoring(anchoring: AnchoringVector) -> AnchoringVector:
    """Make an anchoring's ``u`` and ``v`` perpendicular, as near as can be.

    QuickNII and VisuAlign make ``u`` and ``v`` perpendicular when they
    read a file (``u`` kept, ``v`` turned to it: QuickNII's
    ``SliceData.unpack``, VisuAlign's ``Slice.recompose``), so they show
    a sheared anchoring as another placement. The anchoring returned here
    lies in the same plane, has the same image centre, and of all
    anchorings with perpendicular axes it is the nearest over the image
    (least squares); those programs read it as written.

    Parameters
    ----------
    anchoring
        The exact anchoring, sheared or not, in QuickNII voxels.

    Returns
    -------
    AnchoringVector
        The perpendicular anchoring, rounded as the export writes it.

    Raises
    ------
    ValueError
        When ``u`` is zero or ``v`` is parallel to it.

    Notes
    -----
    In the plane's basis ``e1 = u / |u|`` and ``e2`` (the part of ``v``
    perpendicular to ``e1``, normalized), ``u = (u1, 0)`` and ``v = (v1,
    v2)``. New axes along ``r1 = (cos a, sin a)`` and ``r2 = (-sin a, cos
    a)`` with lengths ``r1 . u`` and ``r2 . v`` miss ``u`` and ``v`` by
    ``|u|^2 + |v|^2 - (r1 . u)^2 - (r2 . v)^2``, least at ``tan 2a = -2 v1
    v2 / (u1^2 + v2^2 - v1^2)``. A point at image fractions ``(s, t)``
    moves by ``(u' - u)(s - 1/2) + (v' - v)(t - 1/2)``, whose mean square
    over the image is that miss over 12.
    """
    values = np.asarray(anchoring.to_list(), dtype=np.float64)
    origin, u, v = values[:3], values[3:6], values[6:]
    u1 = float(np.linalg.norm(u))
    if u1 == 0.0:
        raise ValueError("the anchoring's u is zero")
    e1 = u / u1
    v1 = _dot(v, e1)
    across = v - v1 * e1
    v2 = float(np.linalg.norm(across))
    if v2 <= 1e-9 * float(np.linalg.norm(v)):
        raise ValueError("the anchoring's v is parallel to its u")
    e2 = across / v2

    angle = 0.5 * math.atan2(-2.0 * v1 * v2, u1 * u1 + v2 * v2 - v1 * v1)
    r1 = math.cos(angle) * e1 + math.sin(angle) * e2
    r2 = math.cos(angle) * e2 - math.sin(angle) * e1
    new_u = _dot(r1, u) * r1
    new_v = _dot(r2, v) * r2
    new_origin = origin + (u + v - new_u - new_v) / 2.0
    numbers = np.concatenate([new_origin, new_u, new_v])
    values = cast("list[float]", numbers.tolist())
    return AnchoringVector(*(round(value, 6) for value in values))


def _dot(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    """Return the dot product of two vectors."""
    return (a @ b).item()


def anchoring_pixel_map(
    source: AnchoringVector,
    target: AnchoringVector,
    width: int,
    height: int,
) -> np.ndarray:
    """Map an image point under one anchoring to the point under another.

    Parameters
    ----------
    source, target
        Two anchorings of one image in one plane.
    width, height
        The image's size in pixels, which the anchorings divide.

    Returns
    -------
    numpy.ndarray, shape (3, 3)
        On ``[x, y, 1]`` in continuous pixel coordinates (top-left corner
        at 0): the point ``target`` takes to the atlas point ``source``
        takes ``(x, y)`` to.
    """
    old = np.asarray(source.to_list(), dtype=np.float64)
    new = np.asarray(target.to_list(), dtype=np.float64)
    new_axes = np.column_stack([new[3:6] / width, new[6:] / height])
    old_affine = np.column_stack([old[3:6] / width, old[6:] / height, old[:3] - new[:3]])
    change = np.linalg.pinv(new_axes) @ old_affine
    return np.vstack([change, [0.0, 0.0, 1.0]])


def markers_on_anchoring(
    markers: Sequence[Sequence[float]],
    exact: AnchoringVector,
    anchoring: AnchoringVector,
    size: tuple[int, int],
) -> list[list[float]]:
    """Carry VisuAlign markers from one anchoring onto another.

    Parameters
    ----------
    markers
        ``[x, y, nx, ny]`` rows against *exact* (continuous pixels: the
        section point ``(nx, ny)`` shows the point ``(x, y)`` of the
        anchored plane); empty for a section without a deformation.
    exact
        The anchoring the markers were made against, sheared or not.
    anchoring
        The anchoring they are written with.
    size
        The image's ``(width, height)`` in pixels.

    Returns
    -------
    list of list of float
        The rows with ``(x, y)`` moved so that *anchoring* takes them where
        *exact* took them. With no *markers*, a coarse identity grid
        (:data:`SHEAR_MARKER_DIVISIONS`) so moved, or no rows when the two
        anchorings differ by less than :data:`SHEAR_TOLERANCE_PX` anywhere
        on the image.
    """
    width, height = size
    change = anchoring_pixel_map(exact, anchoring, width, height)
    rows = np.asarray(markers, dtype=np.float64).reshape(-1, 4)
    if not len(rows):
        corners = np.array(
            [[0.0, 0.0, 1.0], [width, 0.0, 1.0], [0.0, height, 1.0], [width, height, 1.0]]
        )
        moved = corners @ change.T
        if np.abs(moved - corners).max() <= SHEAR_TOLERANCE_PX:
            return []
        grid_x, grid_y = marker_grid((width, height), divisions=SHEAR_MARKER_DIVISIONS)
        rows = np.column_stack([grid_x, grid_y, grid_x, grid_y])
    points = np.column_stack([rows[:, :2], np.ones(len(rows))])
    rows[:, :2] = (points @ change.T)[:, :2]
    return [list(map(float, row)) for row in rows]


def job_export(
    sections: Sequence[dict[str, Any]],
    atlas: dict[str, Any],
    *,
    name: str = "",
    write_markers: bool = False,
) -> dict[str, Any]:
    """Write a job's placed sections as QuickNII / VisuAlign JSON.

    Every anchoring is the section's exact one made perpendicular
    (:func:`perpendicular_anchoring`), which QuickNII and VisuAlign show as
    written. With *write_markers* (``visualign.json``) each section's
    markers carry what that drops, so the file reproduces LangSlice's
    mapping in every reader; without them (``quicknii.json``) the file
    holds the perpendicular placement only.

    Parameters
    ----------
    sections
        One row per section: ``filename``, ``width``, ``height``, ``nr``,
        ``pixel_to_atlas_um`` and optionally ``markers`` (VisuAlign's
        ``[x, y, nx, ny]`` against the exact anchoring, from
        :func:`langslice.core.maps.section_maps.residual_markers`).
    atlas
        The atlas record of ``registration.json`` (name, orientation,
        shape, resolution).
    name
        The series name written into the file.
    write_markers
        Whether to write markers (VisuAlign) or none (QuickNII).

    Returns
    -------
    dict
        The JSON document.
    """
    atlas_name = cast("str", atlas["name"])
    slices: list[SliceExport] = []
    resolution = cast("list[float]", atlas["resolution_um"])
    for entry in sections:
        size = cast("tuple[int, int]", (entry["width"], entry["height"]))
        exact = to_target_grid(
            anchoring_from_pixel_map(entry["pixel_to_atlas_um"], *size, atlas),
            atlas_name,
            resolution,
        )
        anchoring = perpendicular_anchoring(exact)
        markers: list[list[float]] = []
        if write_markers:
            given = cast("list[list[float]]", entry.get("markers") or [])
            markers = markers_on_anchoring(given, exact, anchoring, size)
        filename = cast("str", entry["filename"])
        slices.append(
            SliceExport(
                filename=os.path.basename(filename),
                anchoring=anchoring,
                width=size[0],
                height=size[1],
                nr=cast("int", entry["nr"]),
                markers=markers,
            )
        )
    return export_to_dict(QUINTExport(target=_resolve_target(atlas_name), slices=slices, name=name))


QUICKNII_FILE = "quicknii.json"
VISUALIGN_FILE = "visualign.json"
SECTION_NUMBER = re.compile(r"_s(\d+)")
NUMBER_DIGITS = 3
PNG_COMPRESSION = 1


def base_name(filename: str) -> str:
    """The last path component of *filename* (``/`` and ``\\`` both separate)."""
    return re.split(r"[\\/]", filename)[-1]


def section_number(filename: str) -> int | None:
    """The one ``_sNNN`` section number in *filename*'s base name, else None."""
    found = SECTION_NUMBER.findall(os.path.splitext(base_name(filename))[0])
    return int(found[0]) if len(found) == 1 else None


def section_numbers(filenames: Sequence[str]) -> list[int]:
    """Number the exported sections.

    Parameters
    ----------
    filenames
        The image filenames of every section of the stack, in its order.

    Returns
    -------
    list of int
        Each filename's ``_sNNN`` number when every one has exactly one and
        they are all different, else 1, 2, ... in the stack's order.
    """
    parsed = [section_number(name) for name in filenames]
    numbers = [number for number in parsed if number is not None]
    if len(numbers) == len(parsed) and len(set(numbers)) == len(numbers):
        return numbers
    return list(range(1, len(filenames) + 1))


def copy_filename(filename: str, number: int) -> str:
    """Name the PNG copy of a section image.

    Parameters
    ----------
    filename
        The section's image filename.
    number
        Its section number in the export.

    Returns
    -------
    str
        ``<stem>.png`` when the stem's one ``_sNNN`` is *number*, else
        ``<stem>_sNNN.png`` with NNN zero-padded to three digits.
    """
    stem = Path(filename).stem
    if section_number(filename) == number:
        return f"{stem}.png"
    return f"{stem}_s{number:0{NUMBER_DIGITS}d}.png"


def write_copies(
    folder: Path,
    copies: Sequence[tuple[str, np.ndarray]],
    previous: Iterable[str],
) -> list[Path]:
    """Write the PNG copies and remove the ones an earlier export left.

    Parameters
    ----------
    folder
        The exports folder, which holds the QUINT files.
    copies
        ``(copy filename, 8-bit image)`` per section.
    previous
        The copy filenames the folder's QUINT file named before this
        export; those not written now are removed.

    Returns
    -------
    list of Path
        The files written.
    """
    written: list[Path] = []
    for name, pixels in copies:
        path = folder / name
        with atomic_file(path) as handle:
            Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(
                handle, format="PNG", compress_level=PNG_COMPRESSION
            )
        written.append(path)
    keep = {name for name, _pixels in copies}
    for name in previous:
        base = Path(name).name
        stale = folder / base
        if base in keep or stale.suffix.lower() != ".png" or not stale.is_file():
            continue
        try:
            stale.unlink()
        except OSError:
            logger.warning("Could not remove the old copy %s", stale, exc_info=True)
    return written


def quint_copies(exports_dir: Path) -> list[str]:
    """Return the image filenames the folder's ``quicknii.json`` names.

    Parameters
    ----------
    exports_dir
        The job's exports folder.

    Returns
    -------
    list of str
        The ``filename`` of each slice (its last path component): the PNG
        copies an export wrote beside it. Empty when there is no readable
        file.
    """
    try:
        document = json.loads((exports_dir / QUICKNII_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    slices = document.get("slices") if isinstance(document, dict) else None
    if not isinstance(slices, list):
        return []
    names: list[str] = []
    for entry in slices:
        name = entry.get("filename") if isinstance(entry, dict) else None
        if isinstance(name, str) and Path(name).name:
            names.append(Path(name).name)
    return names


QUINT_FILES = ((QUICKNII_FILE, "quicknii", False), (VISUALIGN_FILE, "visualign", True))


def stack_numbers(state: Stack) -> dict[str, int]:
    """Section id -> its number in the QUINT files (:func:`section_numbers`
    over every section of the stack, in order)."""
    ids = [record.id for record in state.in_order()]
    return dict(zip(ids, section_numbers(ids), strict=True))


def quint_paths(state: Stack, out: Path) -> list[tuple[str, str]]:
    """``(path, kind)`` of the files :func:`write_quint` would write in
    *out*: the image copy of each placed section, then the two documents."""
    numbers = stack_numbers(state)
    paths = [
        (str(out / copy_filename(record.id, numbers[record.id])), "quint_image")
        for record in placed_sections(state)
    ]
    paths += [(str(out / name), kind) for name, kind, _markers in QUINT_FILES]
    return paths


def write_quint(placed: Placed, out: Path) -> tuple[list[tuple[str, str]], list[str]]:
    """Write the stack's QUINT files and image copies in *out*: ``(path,
    kind)`` of each file written, and the sections written. Nothing is
    written when no section has a placement."""
    from langslice.core.pictures.layers import atlas_facts

    state, workspace = placed.state, placed.workspace
    facts = atlas_facts(workspace.atlas)
    files: list[tuple[str, str]] = []
    rows: list[dict[str, Any]] = []
    sections: list[str] = []
    copies: list[tuple[str, np.ndarray]] = []
    numbers = stack_numbers(state)
    for record in placed_sections(state):
        try:
            frame = section_frame(state, workspace, record)
            warp, _stored = placed.warp(record)
            markers = [] if warp is None else residual_markers(frame, warp)
        except (OSError, ValueError):
            logger.warning("Not exported: %s", record.id, exc_info=True)
            continue
        number = numbers[record.id]
        copy_name = copy_filename(record.id, number)
        rows.append(
            {
                "filename": copy_name,
                "nr": number,
                "width": frame.file_size[0],
                "height": frame.file_size[1],
                "pixel_to_atlas_um": frame.pixel_to_atlas_um(),
                "markers": markers,
            }
        )
        sections.append(record.id)
        try:
            copies.append((copy_name, image_plane(workspace, record, PREPROCESSED)))
        except (OSError, ValueError):
            logger.warning("No image copy of %s", record.id, exc_info=True)
    if not rows:
        return files, []
    previous = quint_copies(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        written = write_copies(out, copies, previous)
        files += [(str(path), "quint_image") for path in written]
    except OSError:
        logger.warning("Could not write the QUINT image copies", exc_info=True)
    for name, kind, with_markers in QUINT_FILES:
        path = out / name
        try:
            document = job_export(rows, facts, write_markers=with_markers)
            write_json_atomic(str(path), document)
        except (OSError, ValueError, KeyError):
            logger.warning("Could not write %s", name, exc_info=True)
            continue
        files.append((str(path), kind))
    return files, sections


@dataclass(frozen=True)
class Quint:
    """QuickNII and VisuAlign: both files and their images, written
    together; *name* is the file a person opens (see the module text)."""

    name: str
    label: str
    about: str
    menu: bool = True
    slow: str = ""

    def write(self, placed: Placed, out: Path) -> Written:
        """Write both QUINT files and the images (``PRECONDITION`` when no
        section has a placement)."""
        started = time.perf_counter()
        opens = out / f"{self.name}.json"
        if not placed.persist:
            return Written(path=str(opens), files=quint_paths(placed.state, out), written=False)
        files, sections = write_quint(placed, out)
        if str(opens) not in {path for path, _kind in files}:
            raise nothing_placed()
        count = sum(1 for path, kind in files if kind == "quint_image")
        return Written(
            path=str(opens),
            message=f"{count} sections",
            files=files,
            sections=sections,
            seconds=time.perf_counter() - started,
        )
