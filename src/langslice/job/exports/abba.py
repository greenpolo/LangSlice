"""A job's registrations as an ABBA project file (``.abba``)."""

from __future__ import annotations

import io
import json
import logging
import math
import statistics
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast
from xml.etree import ElementTree

import numpy as np
import tifffile
from PIL import Image

from langslice.core.jsonable import Json, JsonObject
from langslice.core.maps.section_maps import SWAP, section_frame
from langslice.core.refusal import RefusedError
from langslice.job.converting import full_copy
from langslice.job.exports.placed import (
    AbbaFacts,
    ErrorUm,
    Placed,
    Skipped,
    Written,
    nothing_placed,
    placed_records,
    split,
)
from langslice.job.exports.tps_landmarks import world_landmarks
from langslice.runtime import executor
from langslice.runtime.files import atomic_file

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.section import SectionRecord

logger = logging.getLogger(__name__)

CENTRE_MM = (5.69, 4.0)
AXIS_OFFSET_MM = 0.985
LOCATION_TO_ATLAS_Z_MM = 0.99
ABBA_ATLASES = frozenset(f"allen_mouse_{um}um" for um in (10, 25, 50, 100))
PLANE_TOLERANCE_MM = 1e-4
MM_PER_UM = 1e-3
ABBA_VERSION = "0.25.0"
DATASET_FILE = "_bdvdataset_0.xml"
CONVERTER = "class net.imglib2.display.RealARGBColorConverterFactory$Imp"
CHANNEL_COLORS = (
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 0, 255),
    (0, 255, 255),
    (255, 255, 0),
)
GRAY = (255, 255, 255)
WARP_HALF_DEPTH_MM = 0.5
WARP_REACH_MM = 50.0
RGB_MODES = {"RGB": 3, "RGBA": 4, "P": 3, "CMYK": 4, "YCbCr": 3}
IDENTITY_3D = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def reslice_matrix(rotation_x: float, rotation_y: float) -> np.ndarray:
    """ABBA's linear map from atlas (ML, DV, AP) mm to world mm."""
    tan_x, tan_y = math.tan(rotation_x), math.tan(rotation_y)
    cos_x, cos_y = math.cos(rotation_x), math.cos(rotation_y)
    return np.array(
        [[1.0 / cos_y, -tan_x * tan_y, 0.0], [0.0, 1.0 / cos_x, 0.0], [tan_y, -tan_x / cos_y, 1.0]]
    )


def rotations(pitch_deg: float, yaw_deg: float) -> tuple[float, float]:
    """LangSlice's cutting angles in degrees as ABBA's slicing rotations in radians."""
    return -math.radians(pitch_deg), -math.radians(yaw_deg)


def atlas_um_to_world(rotation_x: float, rotation_y: float) -> np.ndarray:
    """3x4: BrainGlobe ``asr`` micrometres to ABBA's world millimetres."""
    reorder = np.zeros((3, 3))
    reorder[0, 2] = reorder[1, 1] = reorder[2, 0] = MM_PER_UM
    matrix = reslice_matrix(rotation_x, rotation_y)
    offset = -matrix @ np.array([*CENTRE_MM, 0.0]) + np.array([0.0, 0.0, AXIS_OFFSET_MM])
    return np.column_stack([matrix @ reorder, offset])


@dataclass(frozen=True)
class AbbaPlacement:
    """One section's linear placement: slicing-axis position, source and file maps to world."""

    location_mm: float
    affine_mm: np.ndarray
    file_to_world: np.ndarray
    native_to_world: np.ndarray
    voxel_mm: float


def check_atlas(name: str, orientation: str, plane: str) -> None:
    """``ValueError`` for an atlas or plane ABBA's frame here does not hold."""
    if name not in ABBA_ATLASES or orientation != "asr":
        raise ValueError(f"ABBA's Allen CCFv3 atlas cannot hold a registration to {name}")
    if plane != "coronal":
        raise ValueError(f"ABBA opens coronal sections only, not {plane}")


def abba_placement(frame: SectionFrame, rotation_x: float, rotation_y: float) -> AbbaPlacement:
    """A section's linear placement in ABBA's world."""
    check_atlas(frame.atlas.name, frame.atlas.orientation, frame.placement.slicing_plane)
    to_world = atlas_um_to_world(rotation_x, rotation_y)
    native_world = to_world[:, :3] @ (np.asarray(frame.native_to_um, dtype=np.float64) @ SWAP)
    native_world[:, 2] += to_world[:, 3]
    file_world = native_world @ np.asarray(frame.file_to_native(), dtype=np.float64)
    width, height = frame.file_size
    corners = np.array(
        [[-0.5, -0.5], [width - 0.5, -0.5], [-0.5, height - 0.5], [width - 0.5, height - 0.5]]
    )
    depth = np.column_stack([corners, np.ones(4)]) @ file_world[2]
    spread = float(np.ptp(depth))
    if spread > PLANE_TOLERANCE_MM:
        raise ValueError(
            "the section is not cut at the stack's cutting angles in ABBA "
            f"(its depth changes by {spread * 1000:.2f} um)"
        )
    voxel = float(frame.file_um_per_px) * MM_PER_UM
    if not math.isfinite(voxel) or voxel <= 0:
        raise ValueError("the section has no pixel size")
    source_to_file = np.array(
        [[1 / voxel, 0.0, (width - 1) / 2.0], [0.0, 1 / voxel, (height - 1) / 2.0], [0, 0, 1.0]]
    )
    file_to_world = np.vstack([file_world[:2], [0.0, 0.0, 1.0]])
    return AbbaPlacement(
        location_mm=float(np.mean(depth)),
        affine_mm=file_to_world @ source_to_file,
        file_to_world=file_to_world,
        native_to_world=np.vstack([native_world[:2], [0.0, 0.0, 1.0]]),
        voxel_mm=voxel,
    )


@dataclass(frozen=True)
class AbbaWarp:
    """One section's warp step: landmark pairs in world millimetres."""

    source_mm: np.ndarray
    target_mm: np.ndarray
    parameters: dict[str, str]


@dataclass(frozen=True)
class AbbaSlice:
    """One section as ABBA opens it: file, channels, voxel size, placement and warp pairs."""

    path: Path
    size: tuple[int, int]
    channels: int
    rgb: bool
    voxel_mm: float
    location_mm: float
    affine_mm: np.ndarray
    warp: AbbaWarp | None

    def color(self, channel: int) -> tuple[int, int, int]:
        """A channel's display colour."""
        return GRAY if self.channels == 1 else CHANNEL_COLORS[channel % len(CHANNEL_COLORS)]


def _add(
    parent: ElementTree.Element, tag: str, text: object = None, **attributes: str
) -> ElementTree.Element:
    """Append the element *tag* to *parent*, holding *text* when given."""
    element = ElementTree.SubElement(parent, tag, attributes)
    if text is not None:
        element.text = str(text)
    return element


def _fields(parent: ElementTree.Element, tag: str, **fields: object) -> ElementTree.Element:
    """Append the element *tag* holding one child element per field, in order."""
    element = _add(parent, tag)
    for name, value in fields.items():
        _add(element, name, value)
    return element


def _named(setups: ElementTree.Element, block: str, tag: str, values: list[str]) -> None:
    """Append the attribute block *block*: one *tag* per value, its id and name."""
    attributes = _add(setups, "Attributes", name=block)
    for index, value in enumerate(values):
        _fields(attributes, tag, id=index, name=value)


def _opener(item: AbbaSlice) -> JsonObject:
    """How Bio-Formats opens one section's file."""
    return {
        "opt": "",
        "unit": "MILLIMETER",
        "nReader": 10,
        "defaultBlockSize": True,
        "blockSize": [512, 512, 1],
        "splitRGB": item.rgb,
        "to16bits": False,
        "autoPyramidize": True,
        "type": "BIOFORMATS",
        "location": str(item.path),
        "id": 0,
        "nChannels": item.channels,
    }


def dataset_xml(slices: list[AbbaSlice]) -> str:
    """The BigDataViewer dataset that opens every section's channels."""
    root = ElementTree.Element("SpimData", version="0.2")
    _add(root, "BasePath", DATASET_FILE, type="relative")
    sequence = _add(root, "SequenceDescription")
    loader = _add(sequence, "ImageLoader", format="spimreconstruction.openersimageloader")
    _add(loader, "version", "0.23.4")
    _add(loader, "openers", json.dumps([_opener(item) for item in slices], separators=(",", ":")))
    setups = _add(sequence, "ViewSetups")
    registrations = ElementTree.Element("ViewRegistrations")
    channels = [(i, item, c) for i, item in enumerate(slices) for c in range(item.channels)]
    for setup, (index, item, channel) in enumerate(channels):
        voxel = repr(float(item.voxel_mm))
        name, size = f"{item.path.name}-ch_{channel}", f"{item.size[0]} {item.size[1]} 1"
        view = _fields(setups, "ViewSetup", id=setup, name=name, size=size)
        _fields(view, "voxelSize", unit="mm", size=f"{voxel} {voxel} 1.0")
        _fields(
            view,
            "attributes",
            filename=index,
            seriesindex=0,
            illumination=0,
            imagename=index,
            channel=channel,
            tile=setup,
            angle=0,
            displaysettings=setup,
        )
        held = _add(registrations, "ViewRegistration", timepoint="0", setup=str(setup))
        transform = _add(held, "ViewTransform", type="affine")
        _add(transform, "affine", f"{voxel} 0.0 0.0 0.0 0.0 {voxel} 0.0 0.0 0.0 0.0 1.0 0.0")
    names = [item.path.name for item in slices]
    _named(setups, "filename", "filename", names)
    _fields(_add(setups, "Attributes", name="seriesindex"), "seriesindex", id=0)
    _named(setups, "illumination", "Illumination", ["0"])
    _named(setups, "imagename", "imagename", names)
    widest = max(item.channels for item in slices)
    _named(setups, "channel", "Channel", [f"ch_{c}" for c in range(widest)])
    _named(setups, "tile", "Tile", [str(setup) for setup in range(len(channels))])
    _named(setups, "angle", "Angle", ["0"])
    display = _add(setups, "Attributes", name="displaysettings")
    for setup, (_index, item, channel) in enumerate(channels):
        red, green, blue = item.color(channel)
        _fields(
            display,
            "Displaysettings",
            id=setup,
            isset="true",
            color=f"{red} {green} {blue} 255",
            min=0.0,
            max=255.0,
            Projection_Mode="Sum",
            islabelimage="false",
            lutname=None,
        )
    timepoints = _add(sequence, "Timepoints", type="range")
    _add(timepoints, "first", 0)
    _add(timepoints, "last", 0)
    _add(sequence, "MissingViews")
    root.append(registrations)
    ElementTree.indent(root)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{ElementTree.tostring(root, "unicode")}\n'


def sources_json(slices: list[AbbaSlice]) -> list[JsonObject]:
    """Every channel source, as ABBA's ``sources.json``."""
    rows: list[JsonObject] = []
    for item in slices:
        for channel in range(item.channels):
            red, green, blue = item.color(channel)
            rows.append(
                {
                    "source_name": f"{item.path.name}-ch_{channel}",
                    "source_class": "bdv.SpimSource",
                    "converter_class": CONVERTER,
                    "source_id": len(rows),
                    "color": ((255 << 24) | (red << 16) | (green << 8) | blue) - (1 << 32),
                    "converter_setup_min": 0.0,
                    "converter_setup_max": 255.0,
                    "sac": {"spimdata": {"datalocation": DATASET_FILE}, "viewsetup": len(rows)},
                    "string_metadata": {},
                }
            )
    return rows


def _register(kind: str, transform: str, parameters: Json, name: str) -> JsonObject:
    """A registration step as ABBA's ``RegisterSliceAction``."""
    registration: JsonObject = {
        "type": kind,
        "transform": transform,
        "parameters": parameters,
        "name": name,
    }
    return {
        "type": "RegisterSliceAction",
        "fixed_sources_preprocess": {"type": "SourcesIdentity"},
        "moving_sources_preprocess": {"type": "SourcesIdentity"},
        "registration": registration,
    }


def _warp_step(warp: AbbaWarp, location_mm: float, name: str) -> JsonObject:
    """The warp step as ABBA's ``BigWarpSource2DRegistration``."""
    spline: JsonObject = {
        "type": "ThinplateSplineTransform",
        "srcPts": cast("Json", np.asarray(warp.target_mm).T.tolist()),
        "tgtPts": cast("Json", np.asarray(warp.source_mm).T.tolist()),
    }
    reach = WARP_REACH_MM
    transform: JsonObject = {
        "type": "BoundedRealTransform",
        "realTransform": {
            "type": "InvertibleWrapped2DTransformAs3D",
            "wrappedTransform": {
                "type": "WrappedIterativeInvertibleRealTransform",
                "wrappedTransform": spline,
            },
        },
        "interval_min": [-reach, -reach, location_mm - WARP_HALF_DEPTH_MM],
        "interval_max": [reach, reach, location_mm + WARP_HALF_DEPTH_MM],
    }
    parameters: Json = dict(warp.parameters)
    return _register(
        "BigWarpSource2DRegistration", json.dumps(transform, indent=2), parameters, name
    )


def _slice_entry(item: AbbaSlice, first: int) -> JsonObject:
    """One slice's actions; its sources are numbered from *first*."""
    rows = cast("list[list[float]]", np.asarray(item.affine_mm).tolist())
    (a, b, x), (c, d, y) = rows[0], rows[1]
    numbers: list[Json] = [a, b, 0.0, x, c, d, 0.0, y, 0.0, 0.0, 1.0, 0.0]
    affine = json.dumps({"affinetransform3d": numbers}, indent=2)
    compact = {"transform": json.dumps(numbers, separators=(",", ":")), "pz": "0"}
    name = item.path.name
    indexes: list[Json] = list(range(first, first + item.channels))
    actions: list[Json] = [
        {
            "type": "CreateSliceAction",
            "original_sources": {"source_indexes": indexes},
            "original_location": item.location_mm,
            "final_thicknessCorrection": 1.0,
            "final_zShiftCorrection": 0.0,
        },
        {
            "type": "MoveSliceAction",
            "z_mm": item.location_mm - LOCATION_TO_ATLAS_Z_MM,
            "location": item.location_mm,
        },
        _register("AffineRegistration", affine, compact, f"LangSlice affine [{name}]"),
    ]
    if item.warp is not None:
        actions.append(_warp_step(item.warp, item.location_mm, f"LangSlice warp [{name}]"))
    return {"actions": actions, "preTransform": {"affinetransform3d": list(IDENTITY_3D)}}


def project_bytes(slices: list[AbbaSlice], rotation_x: float, rotation_y: float) -> bytes:
    """The whole ``.abba`` file: ``sources.json``, ``state.json`` and the dataset."""
    entries: list[Json] = []
    first = 0
    for item in slices:
        entries.append(_slice_entry(item, first))
        first += item.channels
    state: JsonObject = {
        "version": ABBA_VERSION,
        "rotationX": float(rotation_x),
        "rotationY": float(rotation_y),
        "slices_state_list": entries,
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("sources.json", json.dumps(sources_json(slices), indent=2))
        archive.writestr("state.json", json.dumps(state, indent=2))
        archive.writestr(DATASET_FILE, dataset_xml(slices))
    return buffer.getvalue()


def image_channels(path: Path) -> tuple[int, bool]:
    """The channel sources Bio-Formats opens a file as, and whether it is RGB."""
    if path.suffix.lower() in {".tif", ".tiff"}:
        with tifffile.TiffFile(path) as tiff:
            series = tiff.series[0]
            shape = dict(zip(series.axes, series.shape, strict=True))
        if "S" in shape:
            return int(shape["S"]) * int(shape.get("C", 1)), True
        return int(shape.get("C", shape.get("I", 1))), False
    try:
        with Image.open(path) as image:
            mode = image.mode
    except OSError as exc:
        raise ValueError(f"{path.name}: not an image file ABBA can open ({exc})") from exc
    return (RGB_MODES[mode], True) if mode in RGB_MODES else (1, False)


def abba_slice(
    stack: Placed, angles: tuple[float, float], section: SectionRecord
) -> tuple[AbbaSlice, ErrorUm | None] | Skipped:
    """One section in ABBA's terms and its warp's error, or the section skipped with why."""
    try:
        frame = section_frame(stack.state, stack.workspace, section)
        placement = abba_placement(frame, *angles)
        path = full_copy(stack.workspace.image_path(section.id))
        channels, rgb = image_channels(path)
        record = stack.warp(section)
        marks = None
        if record is not None:
            to_world = (placement.file_to_world, placement.native_to_world)
            marks = world_landmarks(frame, record, *to_world)
    except (OSError, ValueError, RefusedError) as exc:
        logger.warning("Not exported to ABBA: %s", section.id, exc_info=True)
        return Skipped(section.id, str(exc))
    warp, error = None, None
    if marks is not None:
        held = marks.error
        parameters = {
            "langslice_record": stack.stored(section) or "",
            "langslice_points": str(len(marks.source_mm)),
            "langslice_p99_error_mm": f"{held.p99_mm:.6f}",
            "langslice_max_error_mm": f"{held.max_mm:.6f}",
        }
        warp = AbbaWarp(marks.source_mm, marks.target_mm, parameters)
        error = ErrorUm.of_mm(held.median_mm, held.p99_mm, held.max_mm)
    width, height = frame.file_size
    item = AbbaSlice(
        path.resolve(),
        (int(width), int(height)),
        channels,
        rgb,
        placement.voxel_mm,
        placement.location_mm,
        placement.affine_mm,
        warp,
    )
    return item, error


def write_abba(stack: Placed) -> Written:
    """Write ``exports/<image folder>.abba``: each placed section's linear placement as an
    affine registration and its deformation as BigWarp landmarks. Refused when the cutting
    angles differ, for an atlas or plane ABBA cannot open, and when no section is written."""
    state = stack.state
    try:
        check_atlas(stack.workspace.settings.atlas, "asr", state.plane)
    except ValueError as exc:
        raise RefusedError(str(exc)) from exc
    if state.mixed_angles:
        raise RefusedError(
            "ABBA slices a stack at one pair of cutting angles; set every section to the same "
            "angles first",
        )
    records, skipped = placed_records(stack)
    angles = rotations(*state.stack_angles)
    outcomes = executor.parallel_map(
        lambda record: abba_slice(stack, angles, record), records, cost=executor.ONE_CORE
    )
    done, failed = split(records, outcomes)
    skipped += failed
    if not done:
        raise nothing_placed(skipped)
    errors = {record.id: error for record, (_item, error) in done if error is not None}
    message = f"{len(done)} sections"
    if errors:
        typical = statistics.median(error.median for error in errors.values())
        message += f", {len(errors)} with their warp ({typical:.0f} µm from LangSlice's"
        message += " at the median)"
    target = stack.out / f"{Path(stack.workspace.image_folder).name or 'langslice'}.abba"
    target.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(target) as handle:
        handle.write(project_bytes([item for _record, (item, _error) in done], *angles))
    return Written(
        path=target,
        message=message,
        files=[target],
        sections=[record.id for record, _outcome in done],
        skipped=skipped,
        facts=AbbaFacts(warped=sorted(errors), warp_error_um=errors),
    )
