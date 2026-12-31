"""``registration.json``: the stack's registration in public units, derived from the state and
never read back (``docs/reference/file_formats.md``)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import langslice
from langslice.core.maps.section_maps import placement_problem, section_frame
from langslice.core.space import AtlasFacts, atlas_facts
from langslice.job.exports.placed import Placed, Written
from langslice.job.folder.layout import IMAGES_ARE_PARENT, REGISTRATION_FILE, job_folder_for
from langslice.runtime.files import write_json_atomic

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import SectionFrame
    from langslice.core.stack.section import SectionRecord

REGISTRATION_FORMAT_VERSION = 2
SCALE_UNKNOWN = (
    "pixel size unknown: neither the file nor the host gives one, so the "
    "section image's width is mapped onto the atlas plane's width at this "
    "position (uncalibrated), as the pictures draw it"
)


@dataclass(frozen=True)
class SectionPlane:
    """A section's position along the slicing axis and its cutting angles."""

    position_mm: float
    pitch_deg: float
    yaw_deg: float


@dataclass(frozen=True)
class SectionEntry:
    """One section of ``registration.json``; the image fields are None without a placement."""

    id: str
    order: int
    file: str | None
    size: tuple[int, int] | None
    pixel_size_um: float | None
    pixel_to_atlas_um: list[list[float]] | None
    plane: SectionPlane
    rotation_deg: int
    flip: bool
    deformation_record: str | None
    damaged_regions: list[str]
    problem: str | None


@dataclass(frozen=True)
class RegistrationDoc:
    """``registration.json``."""

    format_version: int
    written_by: str
    atlas: AtlasFacts | None
    plane: str
    image_folder: str
    submitted: bool
    sections: list[SectionEntry]


def section_entry(stack: Placed, record: SectionRecord) -> SectionEntry:
    """One section of ``registration.json``."""
    frame: SectionFrame | None = None
    problem = placement_problem(stack.state, record)
    if problem is None:
        try:
            frame = section_frame(stack.state, stack.workspace, record)
        except (OSError, ValueError) as exc:
            problem = str(exc)
        else:
            problem = SCALE_UNKNOWN if frame.calibration_source == "uncalibrated" else None
    return SectionEntry(
        id=record.id,
        order=int(record.index_corrected),
        file=None if frame is None else record.id,
        size=None if frame is None else frame.file_size,
        pixel_size_um=None if frame is None else frame.file_um_per_px,
        pixel_to_atlas_um=None if frame is None else frame.pixel_to_atlas_um().tolist(),
        plane=SectionPlane(record.position_mm, record.pitch_deg, record.yaw_deg),
        rotation_deg=int(record.rotation_deg),
        flip=bool(record.flip),
        deformation_record=stack.stored(record),
        damaged_regions=list(record.damaged_regions),
        problem=problem,
    )


def registration_doc(stack: Placed) -> RegistrationDoc:
    """``registration.json`` of *stack*."""
    state, layout = stack.state, stack.job.layout
    try:
        atlas: AtlasFacts | None = atlas_facts(stack.workspace.atlas)
    except (OSError, ValueError, KeyError):
        atlas = None
    images = stack.workspace.image_folder
    return RegistrationDoc(
        format_version=REGISTRATION_FORMAT_VERSION,
        written_by=f"LangSlice {langslice.__version__}",
        atlas=atlas,
        plane=state.plane,
        image_folder=IMAGES_ARE_PARENT if layout.folder == job_folder_for(images) else images,
        submitted=bool(state.submitted),
        sections=[section_entry(stack, record) for record in state.in_order()],
    )


def write_registration(stack: Placed) -> Written:
    """Write ``registration.json`` atomically."""
    path = stack.job.layout.folder / REGISTRATION_FILE
    write_json_atomic(str(path), asdict(registration_doc(stack)))
    sections = [record.id for record in stack.state.in_order()]
    return Written(path=path, files=[path], sections=sections)
