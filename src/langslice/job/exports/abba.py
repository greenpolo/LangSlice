"""A job's registrations as an ABBA project file (``.abba``)."""

from __future__ import annotations

import html
import io
import json
import math
import statistics
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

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
    Written,
    each_section,
    nothing_placed,
    placed_records,
)
from langslice.job.exports.tps_landmarks import WarpLandmarks, world_landmarks
from langslice.runtime.files import atomic_file

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.section import SectionRecord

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


def rotations(pitch_deg: float, yaw_deg: float) -> tuple[float, float]:
    """LangSlice's cutting angles in degrees as ABBA's slicing rotations in radians."""
    return -math.radians(pitch_deg), -math.radians(yaw_deg)


def atlas_um_to_world(rotation_x: float, rotation_y: float) -> np.ndarray:
    """3x4: BrainGlobe ``asr`` micrometres to ABBA's world millimetres."""
    reorder = np.zeros((3, 3))
    reorder[0, 2] = reorder[1, 1] = reorder[2, 0] = MM_PER_UM
    tan_x, tan_y = math.tan(rotation_x), math.tan(rotation_y)
    cos_x, cos_y = math.cos(rotation_x), math.cos(rotation_y)
    matrix = np.array(
        [[1.0 / cos_y, -tan_x * tan_y, 0.0], [0.0, 1.0 / cos_x, 0.0], [tan_y, -tan_x / cos_y, 1.0]]
    )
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
        location_mm=float(depth.mean()),
        affine_mm=file_to_world @ source_to_file,
        file_to_world=file_to_world,
        native_to_world=np.vstack([native_world[:2], [0.0, 0.0, 1.0]]),
        voxel_mm=voxel,
    )


@dataclass(frozen=True)
class AbbaSlice:
    """One section as ABBA opens it: file, channels, voxel size, placement, and its warp as
    landmark pairs with the stored record they come from."""

    path: Path
    size: tuple[int, int]
    channels: int
    rgb: bool
    placement: AbbaPlacement
    warp: WarpLandmarks | None
    record: str

    def color(self, channel: int) -> tuple[int, int, int]:
        """A channel's display colour."""
        return GRAY if self.channels == 1 else CHANNEL_COLORS[channel % len(CHANNEL_COLORS)]


@dataclass
class _Element:
    """An XML element, written as ``xml.etree`` writes one indented by two spaces."""

    tag: str
    attributes: dict[str, str]
    text: str = ""
    children: list[_Element] = field(default_factory=list["_Element"])

    def xml(self, depth: int = 0) -> str:
        """The element and its children, one line each, ending in a newline."""
        indent = "  " * depth
        start = self.tag + "".join(
            f' {key}="{html.escape(v)}"' for key, v in self.attributes.items()
        )
        if self.children:
            inner = "".join(child.xml(depth + 1) for child in self.children)
            return f"{indent}<{start}>\n{inner}{indent}</{self.tag}>\n"
        if not self.text:
            return f"{indent}<{start} />\n"
        return f"{indent}<{start}>{html.escape(self.text, quote=False)}</{self.tag}>\n"


def _add(parent: _Element, tag: str, text: object = None, **attributes: str) -> _Element:
    """Append the element *tag* to *parent*, holding *text* when given."""
    element = _Element(tag, attributes, "" if text is None else str(text))
    parent.children.append(element)
    return element


def _fields(parent: _Element, tag: str, **fields: object) -> _Element:
    """Append the element *tag* holding one child element per field, in order."""
    element = _add(parent, tag)
    for name, value in fields.items():
        _add(element, name, value)
    return element


def _named(setups: _Element, block: str, tag: str, values: list[str]) -> None:
    """Append the attribute block *block*: one *tag* per value, its id and name."""
    attributes = _add(setups, "Attributes", name=block)
    for index, value in enumerate(values):
        _fields(attributes, tag, id=index, name=value)


def dataset_xml(slices: list[AbbaSlice]) -> str:
    """The BigDataViewer dataset that opens every section's channels with Bio-Formats."""
    root = _Element("SpimData", {"version": "0.2"})
    _add(root, "BasePath", DATASET_FILE, type="relative")
    sequence = _add(root, "SequenceDescription")
    loader = _add(sequence, "ImageLoader", format="spimreconstruction.openersimageloader")
    _add(loader, "version", "0.23.4")
    openers: list[Json] = [
        {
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
        for item in slices
    ]
    _add(loader, "openers", json.dumps(openers, separators=(",", ":")))
    setups = _add(sequence, "ViewSetups")
    registrations = _Element("ViewRegistrations", {})
    channels = [(i, item, c) for i, item in enumerate(slices) for c in range(item.channels)]
    for setup, (index, item, channel) in enumerate(channels):
        voxel = repr(float(item.placement.voxel_mm))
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
    root.children.append(registrations)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n{root.xml()}'


def _register(kind: str, transform: JsonObject, parameters: Json, name: str) -> JsonObject:
    """A registration step as ABBA's ``RegisterSliceAction``."""
    registration: JsonObject = {
        "type": kind,
        "transform": json.dumps(transform, indent=2),
        "parameters": parameters,
        "name": name,
    }
    return {
        "type": "RegisterSliceAction",
        "fixed_sources_preprocess": {"type": "SourcesIdentity"},
        "moving_sources_preprocess": {"type": "SourcesIdentity"},
        "registration": registration,
    }


def _slice_entry(item: AbbaSlice, first: int) -> JsonObject:
    """One slice's actions, its sources numbered from *first*: create, move, the affine and
    the warp as ABBA's ``BigWarpSource2DRegistration`` of a thin-plate spline."""
    at_mm, name = item.placement.location_mm, item.path.name
    (a, b, x), (c, d, y) = item.placement.affine_mm[:2].tolist()
    numbers: list[Json] = [a, b, 0.0, x, c, d, 0.0, y, 0.0, 0.0, 1.0, 0.0]
    affine: JsonObject = {"affinetransform3d": numbers}
    compact: Json = {"transform": json.dumps(numbers, separators=(",", ":")), "pz": "0"}
    indexes: list[Json] = list(range(first, first + item.channels))
    actions: list[Json] = [
        {
            "type": "CreateSliceAction",
            "original_sources": {"source_indexes": indexes},
            "original_location": at_mm,
            "final_thicknessCorrection": 1.0,
            "final_zShiftCorrection": 0.0,
        },
        {"type": "MoveSliceAction", "z_mm": at_mm - LOCATION_TO_ATLAS_Z_MM, "location": at_mm},
        _register("AffineRegistration", affine, compact, f"LangSlice affine [{name}]"),
    ]
    if item.warp is not None:
        spline: JsonObject = {
            "type": "ThinplateSplineTransform",
            "srcPts": item.warp.target_mm.T.tolist(),
            "tgtPts": item.warp.source_mm.T.tolist(),
        }
        transform: JsonObject = {
            "type": "BoundedRealTransform",
            "realTransform": {
                "type": "InvertibleWrapped2DTransformAs3D",
                "wrappedTransform": {
                    "type": "WrappedIterativeInvertibleRealTransform",
                    "wrappedTransform": spline,
                },
            },
            "interval_min": [-WARP_REACH_MM, -WARP_REACH_MM, at_mm - WARP_HALF_DEPTH_MM],
            "interval_max": [WARP_REACH_MM, WARP_REACH_MM, at_mm + WARP_HALF_DEPTH_MM],
        }
        error = item.warp.error
        parameters: Json = {
            "langslice_record": item.record,
            "langslice_points": str(len(item.warp.source_mm)),
            "langslice_p99_error_mm": f"{error.p99_mm:.6f}",
            "langslice_max_error_mm": f"{error.max_mm:.6f}",
        }
        warp_name = f"LangSlice warp [{name}]"
        actions.append(_register("BigWarpSource2DRegistration", transform, parameters, warp_name))
    return {"actions": actions, "preTransform": {"affinetransform3d": list(IDENTITY_3D)}}


def project_bytes(slices: list[AbbaSlice], rotation_x: float, rotation_y: float) -> bytes:
    """The whole ``.abba`` file: ``sources.json``, ``state.json`` and the dataset."""
    entries: list[Json] = []
    sources: list[JsonObject] = []
    for item in slices:
        entries.append(_slice_entry(item, len(sources)))
        for channel in range(item.channels):
            red, green, blue = item.color(channel)
            sources.append(
                {
                    "source_name": f"{item.path.name}-ch_{channel}",
                    "source_class": "bdv.SpimSource",
                    "converter_class": CONVERTER,
                    "source_id": len(sources),
                    "color": ((255 << 24) | (red << 16) | (green << 8) | blue) - (1 << 32),
                    "converter_setup_min": 0.0,
                    "converter_setup_max": 255.0,
                    "sac": {"spimdata": {"datalocation": DATASET_FILE}, "viewsetup": len(sources)},
                    "string_metadata": {},
                }
            )
    state: JsonObject = {
        "version": ABBA_VERSION,
        "rotationX": float(rotation_x),
        "rotationY": float(rotation_y),
        "slices_state_list": entries,
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("sources.json", json.dumps(sources, indent=2))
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


def abba_slice(stack: Placed, angles: tuple[float, float], section: SectionRecord) -> AbbaSlice:
    """One section in ABBA's terms; ``ValueError`` or ``OSError`` when it cannot be."""
    frame = section_frame(stack.state, stack.workspace, section)
    placement = abba_placement(frame, *angles)
    path = full_copy(stack.workspace.image_path(section.id))
    channels, rgb = image_channels(path)
    record = stack.warp(section)
    marks = None
    if record is not None:
        to_world = (placement.file_to_world, placement.native_to_world)
        marks = world_landmarks(frame, record, *to_world)
    width, height = frame.file_size
    size = (int(width), int(height))
    return AbbaSlice(
        path.resolve(), size, channels, rgb, placement, marks, stack.stored(section) or ""
    )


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
    done, failed = each_section(stack, records, lambda record: abba_slice(stack, angles, record))
    skipped += failed
    if not done:
        raise nothing_placed(skipped)
    errors = {
        record.id: ErrorUm.of(item.warp.error) for record, item in done if item.warp is not None
    }
    message = f"{len(done)} sections"
    if errors:
        typical = statistics.median(error.median for error in errors.values())
        message += (
            f", {len(errors)} with their warp ({typical:.0f} \N{MICRO SIGN}m from LangSlice's"
        )
        message += " at the median)"
    target = stack.out / f"{Path(stack.workspace.image_folder).name or 'langslice'}.abba"
    target.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(target) as handle:
        handle.write(project_bytes([item for _record, item in done], *angles))
    return Written(
        path=target,
        message=message,
        files=[target],
        sections=[record.id for record, _item in done],
        skipped=skipped,
        facts=AbbaFacts(warped=sorted(errors), warp_error_um=errors),
    )
