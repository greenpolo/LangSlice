"""Imported placements and the inputs they become, read through the exact inverse of the
geometry the job draws with (:func:`langslice.core.maps.imported.placement_from_pixel_map`)."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.geometry.affine import orientation_matrix
from langslice.core.maps.imported import (
    ANGLE_EPSILON_DEG,
    RecoveredPlacement,
    implied_pixel_size_um,
    placement_from_pixel_map,
)
from langslice.core.maps.section_maps import SWAP
from langslice.core.pictures.borders import atlas_um_per_px
from langslice.core.space import atlas_facts
from langslice.job.exports.quint import (
    from_target_grid,
    quicknii_points_to_atlas_um,
    quicknii_target,
)
from langslice.job.imports.readers import RegistrationEntry, RegistrationFile, match_sections
from langslice.job.imports.readers import read_registration as read_file
from langslice.job.settings.spec import Inputs, read_inputs

if TYPE_CHECKING:
    from langslice.core.maps.section_maps import RenderSizes
    from langslice.core.workspace import Workspace

ASPECT_FRACTION = 0.01
"""An entry whose image's aspect ratio differs from the file's by more gets a problem line."""
OUT_OF_PLANE_UM = 1e-3
"""A placement drawn further off the plane it was registered on gets a problem line."""
MARKERS_NOT_IMPORTED = (
    "The file's VisuAlign nonlinear markers ({count} section(s)) were not imported: "
    "only its linear registration is. LangSlice's nonlinear step replaces them."
)
Turns = Mapping[str, tuple[int, bool]]
Planes = Mapping[str, tuple[float, float, float]]


@dataclass(frozen=True)
class ImportedPlacement:
    """One section's imported placement, the entry it came from, how it matched, the pixel size
    it is read at (and where that came from) and its problem lines."""

    section_id: str
    entry: RegistrationEntry
    match: str
    placement: RecoveredPlacement
    pixel_size_um: float
    pixel_size_source: str
    problems: list[str]

    def transform(self) -> dict[str, object]:
        """The stored-transform record this placement is supplied as."""
        return {
            "kind": "imported",
            "params": list(self.placement.params),
            "physical": self.placement.physical(),
            "calibration": {
                "section_um_per_px": self.placement.render_um_per_px,
                "source": self.pixel_size_source,
            },
            "note": f"imported from {self.entry.filename}",
        }


@dataclass(frozen=True)
class ImportResult:
    """Every matched section's placement, what did not match or place, and the pixel size the
    six numbers are relative to: the job's own, else the median the imported maps imply
    (``pixel_size_source`` ``"imported"``), which the job must then be given."""

    source: RegistrationFile
    placements: list[ImportedPlacement]
    unmatched: list[str]
    missing: list[str]
    refused: dict[str, str]
    pixel_size_um: float | None
    pixel_size_source: str


@dataclass(frozen=True)
class _Matched:
    section_id: str
    rule: str
    entry: RegistrationEntry
    sizes: RenderSizes
    matrix: np.ndarray
    problems: list[str] = field(default_factory=list[str])


def _pixel_map(entry: RegistrationEntry, workspace: Workspace, target: str | None) -> np.ndarray:
    """The entry's 3x3 map ``[fy, fx, 1]`` (fractions of height and width) -> the job atlas's
    micrometres; ``ValueError`` if unreadable or registered to another target."""
    atlas = atlas_facts(workspace.atlas)
    job_target = quicknii_target(atlas.name)
    if entry.anchoring is None:
        raise ValueError(entry.problem or "no anchoring")
    if target is not None and target != job_target:
        raise ValueError(
            f"registered to the target {target}; the job's atlas "
            f"{atlas.name} is exported to {job_target}"
        )
    anchoring = from_target_grid(entry.anchoring, atlas)
    o, u, v = (np.asarray(anchoring[i : i + 3], dtype=np.float64) for i in (0, 3, 6))
    corner, right, down = quicknii_points_to_atlas_um(np.stack([o, o + u, o + v]), atlas)
    return np.column_stack([down - corner, right - corner, corner])


def pixel_map_on(fraction_map: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The fraction map on the pixels of an image of *size* (width, height), centres at
    integers."""
    width, height = float(size[0]), float(size[1])
    to_fractions = np.array(
        [[1.0 / height, 0.0, 0.5 / height], [0.0, 1.0 / width, 0.5 / width], [0.0, 0.0, 1.0]]
    )
    return fraction_map @ to_fractions


def _matched(
    workspace: Workspace,
    entry: RegistrationEntry,
    target: str | None,
    section_id: str,
    turn: tuple[int, bool] | None,
) -> _Matched:
    """One entry's pixel map on its section's file, or on the file as *turn* orients it."""
    from langslice.core.maps.section_maps import render_sizes

    fractions = _pixel_map(entry, workspace, target)
    sizes = render_sizes(workspace, section_id)
    width, height = sizes.file_size
    rotation, flip = turn or (0, False)
    shown = (height, width) if int(rotation) % 180 == 90 else (width, height)
    matched = _Matched(section_id, "", entry, sizes, pixel_map_on(fractions, shown))
    if entry.size is not None:
        ratio = (entry.size[0] / float(entry.size[1])) / (shown[0] / float(shown[1]))
        if abs(ratio - 1.0) > ASPECT_FRACTION:
            matched.problems.append(
                f"registered on a {entry.size[0]} x {entry.size[1]} image, the file is "
                f"{shown[0]} x {shown[1]}: placed by the same fractions of width and height"
            )
    if turn is None:
        return matched
    turned = orientation_matrix(sizes.file_size, int(rotation), bool(flip))
    return replace(matched, matrix=matched.matrix @ SWAP @ turned @ SWAP)


def _stack_size(workspace: Workspace, matched: list[_Matched]) -> tuple[float | None, str]:
    """The pixel size the six numbers are relative to: the sections' own when they all have one
    (None when they differ), else the median the maps imply, ``"imported"``."""
    known = [workspace.calibration(item.section_id) for item in matched]
    implied = [implied_pixel_size_um(item.matrix) for item in matched]
    if not known or any(value is None for value, _source in known):
        return (float(np.median(implied)) if implied else None), "imported"
    sources = {source for _value, source in known}
    values = {float(value) for value, _source in known if value is not None}
    return (values.pop() if len(values) == 1 else None), (
        sources.pop() if len(sources) == 1 else "file"
    )


def _recovered(
    item: _Matched, workspace: Workspace, um_per_px: float, turns: Turns, planes: Planes
) -> RecoveredPlacement:
    return placement_from_pixel_map(
        item.matrix,
        atlas=workspace.atlas,
        plane=workspace.settings.plane,
        sizes=item.sizes,
        file_um_per_px=um_per_px,
        orientation=turns.get(item.section_id),
        at=planes.get(item.section_id),
    )


def _width_mapped(placement: RecoveredPlacement, workspace: Workspace) -> float:
    """The file pixel size that maps the image's width onto the atlas plane's."""
    at = placement.plane
    atlas = workspace.atlas
    cut = AtlasPlanes.at(atlas, workspace.settings.plane, at.position_mm, at.pitch_deg, at.yaw_deg)
    render_um = cut.grid_shape[1] * atlas_um_per_px(atlas) / placement.render_size[0]
    return render_um * placement.file_um_per_px / placement.render_um_per_px


def import_placements(
    source: RegistrationFile | str | os.PathLike[str],
    workspace: Workspace,
    *,
    section_ids: Iterable[str] | None = None,
    orientations: Turns | None = None,
    planes: Planes | None = None,
    registered_on: Literal["file", "oriented"] = "file",
    width_mapped: bool = False,
) -> ImportResult:
    """Every matched section's placement in the job's terms (default: the folder's images).

    *orientations* fixes a section's ``(rotation_deg, flip)``; *planes* its ``(position_mm,
    pitch_deg, yaw_deg)``, the map then projected onto it. *registered_on* ``"oriented"`` reads
    the entries as made on the section as its orientation turns it. A section with no pixel size
    is read at the size the maps imply, or with *width_mapped* at the job's own uncalibrated
    mapping (the image's width onto the atlas plane's, ``"uncalibrated"``). An entry that cannot
    be placed is ``refused``; an ambiguous match raises
    :class:`~langslice.job.imports.readers.AmbiguousMatchError`."""
    from langslice.core.sections.discovery import section_files

    held = source if isinstance(source, RegistrationFile) else read_file(source)
    every = section_files(workspace.image_folder, workspace.images)
    ids = list(every if section_ids is None else section_ids)
    names = [entry.filename for entry in held.entries]
    found = match_sections(names, ids)
    turns, at = orientations or {}, planes or {}
    refused: dict[str, str] = {}
    matched: list[_Matched] = []
    for index, (section_id, rule) in sorted(found.items()):
        turn = turns.get(section_id, (0, False)) if registered_on == "oriented" else None
        try:
            one = _matched(workspace, held.entries[index], held.target or None, section_id, turn)
        except (OSError, ValueError) as exc:
            refused[section_id] = str(exc)
            continue
        matched.append(replace(one, rule=rule))
    stack_size, stack_source = _stack_size(workspace, matched)
    placements: list[ImportedPlacement] = []
    for item in matched:
        value, how = workspace.calibration(item.section_id)
        if value is None:
            value, how = stack_size or 0.0, "imported"
        try:
            placement = _recovered(item, workspace, value, turns, at)
            if width_mapped and how == "imported":
                value, how = _width_mapped(placement, workspace), "uncalibrated"
                placement = _recovered(item, workspace, value, turns, at)
        except ValueError as exc:
            refused[item.section_id] = str(exc)
            continue
        if placement.out_of_plane_um > OUT_OF_PLANE_UM:
            item.problems.append(
                f"drawn {placement.out_of_plane_um:.2f} um from the registered plane"
            )
        placements.append(
            ImportedPlacement(
                item.section_id, item.entry, item.rule, placement, value, how, item.problems
            )
        )
    placed = {section for section, _rule in found.values()}
    return ImportResult(
        source=held,
        placements=placements,
        unmatched=[name for index, name in enumerate(names) if index not in found],
        missing=[section for section in ids if section not in placed],
        refused=refused,
        pixel_size_um=stack_size,
        pixel_size_source=stack_source,
    )


@dataclass(frozen=True)
class ImportedSection:
    """One section an import placed: the entry it matched, by which rule, and where."""

    id: str
    entry: str
    match: str
    position_mm: float
    pitch_deg: float
    yaw_deg: float
    rotation_deg: int
    flip: bool


@dataclass(frozen=True)
class ImportReport:
    """What a registration file's import did: the file, each section placed, the entries that
    matched none, the sections with none, those refused and why, the pixel size the placements
    hold at and where it came from, and the warnings the caller is told."""

    path: str
    format: str
    target: str | None
    aligner: str | None
    sections: list[ImportedSection]
    unmatched: list[str]
    missing: list[str]
    refused: dict[str, str]
    pixel_size_um: float | None
    pixel_size_source: str
    warnings: list[str]


@dataclass(frozen=True)
class RegistrationInputs:
    """An imported registration as a job's supplied inputs (``positions``, ``angles``: the
    median for the stack when every section's agree within
    :data:`~langslice.core.maps.imported.ANGLE_EPSILON_DEG`, else each section's;
    ``orientation``, ``transforms`` and, when nothing gives one, ``pixel_size_um``), and the
    report the caller is told."""

    inputs: Inputs
    report: ImportReport


def _warnings(result: ImportResult, pixel_size: float | None, overridden: list[str]) -> list[str]:
    said: list[str] = []
    if unmatched := result.unmatched:
        said.append(
            f"{len(unmatched)} {'entry' if len(unmatched) == 1 else 'entries'} in the file match "
            f"no section image and were ignored: {unmatched}"
        )
    if missing := result.missing:
        said.append(
            f"{len(missing)} {'section has' if len(missing) == 1 else 'sections have'} no entry "
            f"in the file and no placement: {missing}"
        )
    said += [f"{section}: not imported ({why})" for section, why in result.refused.items()]
    said += [f"{p.section_id}: {problem}" for p in result.placements for problem in p.problems]
    if marked := sum(entry.markers for entry in result.source.entries):
        said.append(MARKERS_NOT_IMPORTED.format(count=marked))
    if pixel_size is not None:
        said.append(
            f"No pixel size was given{' for every file' if overridden else ''}: the job "
            f"maps the sections at {pixel_size:.6g} um per pixel, the size the imported "
            "registration implies (the placements hold at it)."
            + (f" The files' own sizes of {overridden} are replaced by it." if overridden else "")
        )
    return said


def registration_inputs(
    source: str | os.PathLike[str] | RegistrationFile, workspace: Workspace
) -> RegistrationInputs:
    """Import *source* as the supplied inputs a job is made from. The pixel size is the
    caller's or the files' own; otherwise the size the maps imply, which the inputs then carry.
    ``ValueError`` when no section could be placed (``AmbiguousMatchError`` when the entries
    cannot be matched one to one)."""
    from langslice.core.workspace import Workspace as Plain

    held = source if isinstance(source, RegistrationFile) else read_file(source)
    result = import_placements(held, workspace)
    settings = workspace.settings
    given = settings.stack_pixel_size_um is not None or bool(settings.file_pixel_sizes_um)
    pixel_size: float | None = None
    overridden: list[str] = []
    if not given and result.pixel_size_source == "imported" and result.pixel_size_um is not None:
        pixel_size = float(result.pixel_size_um)
        overridden = [p.section_id for p in result.placements if p.pixel_size_source != "imported"]
        if overridden:
            fixed = replace(settings, stack_pixel_size_um=pixel_size, file_pixel_sizes_um={})
            again = Plain(
                settings=fixed,
                image_folder=workspace.image_folder,
                emit=workspace.emit,
                atlas_loader=workspace.atlas_loader,
            )
            result = import_placements(held, again)
    placements = result.placements
    if not placements:
        reasons = "; ".join(f"{name}: {why}" for name, why in result.refused.items())
        raise ValueError(
            f"No section could be placed from {held.path} ({held.format}): "
            + (reasons or f"no entry names a section image here (entries: {result.unmatched[:5]})")
        )
    planes = {p.section_id: p.placement.plane for p in placements}
    pitches = [plane.pitch_deg for plane in planes.values()]
    yaws = [plane.yaw_deg for plane in planes.values()]
    same = max(pitches) - min(pitches) <= ANGLE_EPSILON_DEG
    if same and max(yaws) - min(yaws) <= ANGLE_EPSILON_DEG:
        angles: object = {"pitch": float(np.median(pitches)), "yaw": float(np.median(yaws))}
    else:
        angles = {name: {"pitch": p.pitch_deg, "yaw": p.yaw_deg} for name, p in planes.items()}
    inputs: dict[str, object] = {
        "positions": {name: plane.position_mm for name, plane in planes.items()},
        "angles": angles,
        "orientation": {
            p.section_id: {"flip": p.placement.flip, "rotation_deg": p.placement.rotation_deg}
            for p in placements
        },
        "transforms": {p.section_id: p.transform() for p in placements},
    }
    if pixel_size is not None:
        inputs["pixel_size_um"] = pixel_size
    sections = [
        ImportedSection(
            p.section_id,
            p.entry.filename,
            p.match,
            p.placement.plane.position_mm,
            p.placement.plane.pitch_deg,
            p.placement.plane.yaw_deg,
            p.placement.rotation_deg,
            p.placement.flip,
        )
        for p in placements
    ]
    report = ImportReport(
        path=held.path,
        format=held.format,
        target=held.target or None,
        aligner=held.aligner,
        sections=sections,
        unmatched=result.unmatched,
        missing=result.missing,
        refused=result.refused,
        pixel_size_um=pixel_size if pixel_size is not None else result.pixel_size_um,
        pixel_size_source="imported" if pixel_size is not None else result.pixel_size_source,
        warnings=_warnings(result, pixel_size, overridden),
    )
    return RegistrationInputs(inputs=read_inputs(inputs), report=report)
