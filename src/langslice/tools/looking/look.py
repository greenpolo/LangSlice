"""The ``look`` tool, and the pictures change tools show of what they wrote.

Every picture goes through the job's picture store
(:class:`langslice.job.pictures.ViewStore`) with its recipe and caption, so it
gets a picture number at once, and the reply lists ``[{"id", "caption"}]``
per picture; the tool door sends the pictures with those numbers beside them
and does not save them again. :func:`look_tool` turns the model's arguments
into one :class:`~langslice.core.pictures.look.LookRequest`;
:func:`look_pictures` checks it once and draws it
(:mod:`langslice.core.pictures.look`). A call shows every picture drawn, or
at most ``Job.picture_cap``; the rest are ``not_shown`` with the arguments
that get them. :func:`show_result` draws the picture a change tool shows.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

from PIL import Image

from langslice.core.atlas.levels import OVERLAY_DEPTH
from langslice.core.failures import IMAGE_FAILURES
from langslice.core.pictures import look as looks
from langslice.core.pictures import sheet as sheets
from langslice.core.pictures.look import LookRequest
from langslice.core.pictures.picture import Picture
from langslice.core.pictures.section_layers import known_names
from langslice.core.pictures.sizes import AUTO_RESOLUTION, MIN_RESOLUTION, clamp_resolution
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.pictures import view_number
from langslice.tools.arguments import asked_angles
from langslice.tools.refusal import named_sections
from langslice.tools.run import as_list, pictured

if TYPE_CHECKING:
    from langslice.core.workspace import Workspace
    from langslice.job.job import Job
    from langslice.tools.run import Run

LOOK_TOOL = "look"
SHEET_MODE = "sheet"
UNDER_MODES = ("section", "overlay")


@dataclass(frozen=True)
class Looked:
    """What a call showed: the pictures, their entries, the rest and the failures."""

    pictures: list[Image.Image] = field(default_factory=list)
    entries: list[dict[str, Any]] = field(default_factory=list)
    not_shown: list[dict[str, Any]] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)
    layers: list[dict[str, Any]] = field(default_factory=list)
    sheets: list[dict[str, Any]] = field(default_factory=list)


def save_pictures(
    job: Job,
    workspace: Workspace,
    tool: str,
    drawn: Sequence[Picture],
    arguments: dict[str, Any],
    *,
    tiles: bool = False,
) -> list[dict[str, Any]]:
    """Save *drawn* through the job's picture store; ``[{"id", "caption"}]``.
    *tiles*: a sheet shows them (:meth:`langslice.job.pictures.ViewStore.save`)."""
    if not drawn:
        return []
    placed = any(picture.placed for picture in drawn)
    names = job.views.save(
        tool=tool,
        pictures=list(drawn),
        arguments=arguments,
        atlas=workspace.atlas if placed else None,
        tiles=tiles,
    )
    return [
        {"id": view_number(name), "caption": picture.caption}
        for name, picture in zip(names, drawn, strict=True)
    ]


def split_shown(job: Job, drawn: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    """The pictures a reply shows and the rest: all, or the first ``Job.picture_cap``."""
    cap = job.picture_cap
    if cap is None:
        return list(drawn), []
    return list(drawn[:cap]), list(drawn[cap:])


def not_shown(pictures: Sequence[Picture], mode: str, *, verb: str = "") -> list[dict[str, Any]]:
    """The pictures left out of a reply, each with the arguments that get it:
    of this call again, or with *verb* (``look``, for a change tool's picture)."""
    out: list[dict[str, Any]] = []
    for picture in pictures:
        args = (picture.recipe or {}).get("args") or {}
        sections = list(picture.sections) or list(args.get("sections") or [])
        positions = [float(v) for v in args.get("positions_mm") or []]
        ask = {
            "mode": mode,
            **({"sections": sections} if sections else {}),
            **({"positions_mm": positions} if positions else {}),
        }
        words = ", ".join(f"{key}={value!r}" for key, value in ask.items())
        out.append(
            {
                "mode": mode,
                "sections": sections,
                "positions_mm": positions,
                "caption": picture.caption,
                "how": f"{verb} with {words}"
                if verb
                else f"call again with {words} (the other arguments as before)",
            }
        )
    return out


def look_tool(
    run: Run,
    mode: str,
    sections: list[str],
    images: list[str],
    *,
    positions_mm: list[float] | None = None,
    atlas_layers: list[str] | None = None,
    atlas_opacity: float = 0.5,
    warp: str = "applied",
    resolution: int = 0,
    layers: list[str] | None = None,
    depth: int = OVERLAY_DEPTH,
    registrations: dict[str, int] | None = None,
    sheet: bool = False,
    cutting_angles: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    """Draw and save the pictures of one ``look`` call (the arguments as
    ``tools/descriptions/looking.py`` declares them); return its reply."""
    edge, note = requested_edge(run, resolution)
    request = LookRequest(
        mode=str(mode or "").strip().lower(),
        sections=tuple(as_list(sections)),
        positions_mm=tuple(as_list(positions_mm)),
        images=tuple(as_list(images)),
        atlas_layers=tuple(as_list(atlas_layers)) or None,
        atlas_opacity=atlas_opacity,
        warp=str(warp or "applied").strip().lower(),
        long_edge=edge,
        layers=tuple(as_list(layers)),
        depth=depth,
        cutting_angles=asked_angles(run.job.state, cutting_angles),
    )
    looked = look_pictures(
        run.job,
        run.workspace,
        request,
        registrations=dict(registrations or {}),
        sheet_edge=int(run.max_view_edge) if sheet else None,
    )
    reply: dict[str, object] = {"status": "ok"}
    if note:
        reply["resolution_note"] = note
    if looked.layers:
        reply["layers"] = looked.layers
    reply = pictured(reply, looked)
    if looked.sheets:
        reply["tiled"] = reply["pictures"]
        reply["pictures"] = looked.sheets
    return reply


def requested_edge(run: Run, resolution: float | None) -> tuple[int | None, str]:
    """``(edge, note)``: the long edge a tool's ``resolution`` asks for, held
    between the smallest picture and the largest the model takes (None: the
    run's default), and what the reply says when it was clamped. Only a run
    whose caller sizes the pictures (resolution ``auto``) reads it.
    ``BAD_ARGUMENT`` when ``resolution`` is not a number."""
    if not resolution or run.level != AUTO_RESOLUTION:
        return None, ""
    try:
        return clamp_resolution(resolution, run.max_view_edge)
    except (TypeError, ValueError):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, "resolution is a whole number of pixels."
        ) from None


def look_pictures(
    job: Job,
    workspace: Workspace,
    request: LookRequest,
    *,
    registrations: Mapping[str, int] | None = None,
    sheet_edge: int | None = None,
) -> Looked:
    """Check *request* (sections by any name the stack knows, the other
    fields the model's values) and draw, save and list its pictures.

    ``layers`` (``"all"``: every one) draws the layers scripts left on the
    sections, in mode ``section`` or ``overlay``. *registrations*
    (``{filename: number}``, those modes) draws each section it names under
    that registration of its own, writing nothing; with no ``sections`` only
    those sections are drawn. *sheet_edge* shows the pictures tiled into
    sheets of at most that long edge, every picture saved and numbered as
    usual. Refused: ``BAD_ARGUMENT``, ``NOT_FOUND``, ``STALE_INPUT``,
    ``IO_ERROR``.
    """
    state = job.state
    refs = _strings(request.sections, "sections")
    ids = [record.id for record in named_sections(state, refs, unique=False)]
    shown_under: tuple[tuple[str, int, bool], ...] = ()
    if registrations:
        state, ids, shown_under = _under_registrations(job, request.mode, ids, registrations)
    try:
        positions = tuple(float(v) for v in _strings(request.positions_mm, "positions_mm"))
    except (TypeError, ValueError):
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, message="positions_mm must be numbers."
        ) from None
    atlas_layers = request.atlas_layers
    if atlas_layers is not None:
        atlas_layers = tuple(str(v) for v in _strings(atlas_layers, "atlas_layers"))
    opacity = request.atlas_opacity
    if opacity is not None and not 0.0 <= float(opacity) <= 1.0:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, message="atlas_opacity is between 0 and 1.")
    named = tuple(str(v) for v in _strings(request.layers, "layers"))
    if named:
        _check_layers(job, request.mode, ids, named)
    depth = request.depth
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise RefusedError(RefusalCode.BAD_ARGUMENT, message="depth is a whole number, 0 or more.")
    request = replace(
        request,
        mode=str(request.mode),
        sections=tuple(ids),
        positions_mm=positions,
        images=tuple(str(c) for c in _strings(request.images, "images")),
        atlas_layers=atlas_layers,
        atlas_opacity=None if opacity is None else float(opacity),
        warp=str(request.warp or "applied"),
        long_edge=max(int(request.long_edge), MIN_RESOLUTION) if request.long_edge else None,
        layers=named,
        registrations=shown_under,
    )
    drawn = looks.look(workspace, state, request, store=job.deformations)
    arguments = request.args()
    if shown_under:
        numbers = {name: number for name, number, _held in shown_under}
        arguments["registrations"] = numbers
        drawn = [_under_number(picture, numbers) for picture in drawn]
    if sheet_edge:
        return _sheet_reply(job, workspace, drawn, request.mode, arguments, int(sheet_edge))
    shown, rest = split_shown(job, drawn)
    entries = save_pictures(job, workspace, LOOK_TOOL, shown, arguments)
    return Looked(
        pictures=[picture.image for picture in shown],
        entries=entries,
        not_shown=not_shown(rest, request.mode),
        layers=_layer_notes(shown, entries),
    )


def _under_number(picture: Picture, numbers: Mapping[str, int]) -> Picture:
    """*picture* noting the registration its section is drawn under."""
    if not picture.sections or picture.sections[0] not in numbers:
        return picture
    name = picture.sections[0]
    return replace(picture, noted={**picture.noted, "registrations": {name: numbers[name]}})


def _strings(value: Any, name: str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, message=f"{name} must be a list.")
    return list(value)


def _under_registrations(
    job: Job,
    mode: str,
    ids: list[str],
    registrations: Mapping[str, Any],
) -> tuple[Any, list[str], tuple[tuple[str, int, bool], ...]]:
    """``(state, ids, shown)``: a copy of the job's state with each section
    *registrations* names under that registration of its own, the sections to
    draw, and ``(section, number, held)`` per section named. Nothing is written."""
    from langslice.tools.changing import registrations as ops_registrations

    if mode not in UNDER_MODES:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT, message="registrations are drawn in mode section or overlay."
        )
    if not isinstance(registrations, Mapping):
        raise RefusedError(RefusalCode.BAD_ARGUMENT, message="registrations is {filename: number}.")
    trial = copy.deepcopy(job.state)
    shown: list[tuple[str, int, bool]] = []
    for ref, number in registrations.items():
        record, entry, held = ops_registrations.entry_for(job, ref, cast("object", number))
        if ids and record.id not in ids:
            raise RefusedError(
                RefusalCode.BAD_ARGUMENT,
                message=f"registrations names {record.id}, which is not "
                "among the sections to draw; add it to sections, or leave sections "
                "empty.",
            )
        copy_ = trial.by_id(record.id)
        assert copy_ is not None
        copy_.flip = entry.flip
        copy_.rotation_deg = entry.rotation_deg
        copy_.transform = entry.transform
        copy_.deformation = entry.deformation
        number = cast("int", entry.registration)
        shown.append((record.id, number, held == number))
    drawn = ids or [name for name, _number, _held in shown]
    return trial, drawn, tuple(shown)


def _check_layers(job: Job, mode: str, ids: Sequence[str], names: Sequence[str]) -> None:
    if mode not in UNDER_MODES:
        raise RefusedError(
            RefusalCode.BAD_ARGUMENT,
            message="layers are drawn on pictures of mode section or overlay.",
        )
    held = known_names(job.state, ids)
    unknown = [name for name in names if name != "all" and name not in held]
    if unknown:
        raise RefusedError(
            RefusalCode.NOT_FOUND,
            unknown=unknown,
            layers=held,
            message=f"No drawn section has a layer named {', '.join(unknown)}; "
            f"the layers: {', '.join(held) or 'none'}.",
        )


def _layer_notes(
    shown: Sequence[Picture], entries: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The layers each shown picture drew or could not draw, with its number."""
    return [
        {"picture": entry["id"], "section": picture.sections[0] if picture.sections else "", **item}
        for picture, entry in zip(shown, entries, strict=False)
        for item in picture.facts.get("layers") or []
    ]


def _tile_label(picture: Picture) -> str:
    what = ", ".join(picture.sections)
    if not what and picture.facts.get("position_mm") is not None:
        what = f"atlas at {float(picture.facts['position_mm']):.2f} mm"
    return f"{what} ({picture.mode})" if what else str(picture.mode)


def _sheet_reply(
    job: Job,
    workspace: Workspace,
    drawn: list[Picture],
    mode: str,
    arguments: dict[str, Any],
    long_edge: int,
) -> Looked:
    """Every picture saved as usual (as tiles), then shown tiled into sheets of
    at most :data:`~langslice.core.pictures.sheet.MAX_TILES`, each saved as a
    picture of its own (mode ``sheet``) whose recipe lists its tiles."""
    entries = save_pictures(job, workspace, LOOK_TOOL, drawn, arguments, tiles=True)
    made: list[Picture] = []
    parts: list[list[dict[str, Any]]] = []
    for start in range(0, len(drawn), sheets.MAX_TILES):
        part = list(
            zip(
                drawn[start : start + sheets.MAX_TILES],
                entries[start : start + sheets.MAX_TILES],
                strict=True,
            )
        )
        numbers = ", ".join(str(entry["id"]) for _picture, entry in part)
        sheet = sheets.tile(
            [
                sheets.Tile(picture.image, entry["id"], _tile_label(picture))
                for picture, entry in part
            ],
            long_edge,
            title=f"sheet of pictures {numbers}: each tile one picture, scaled down; "
            "zoom a box on a tile to draw that picture's box",
        )
        caption = (
            f"sheet of {len(part)} {mode} pictures, each scaled to "
            f"{sheet.scale:.2f} of its size: "
            + "; ".join(f"picture {entry['id']}: {picture.caption}" for picture, entry in part)
        )
        sections = tuple(dict.fromkeys(name for picture, _ in part for name in picture.sections))
        made.append(
            Picture(
                sheet.image,
                caption=caption,
                sections=sections,
                mode=SHEET_MODE,
                recipe=sheets.recipe(sheet),
            )
        )
        parts.append([entry for _picture, entry in part])
    names = job.views.save(tool=LOOK_TOOL, pictures=made, arguments={**arguments, "sheet": True})
    listed: list[dict[str, Any]] = []
    for name, picture, tiled in zip(names, made, parts, strict=True):
        number = view_number(name)
        for entry in tiled:
            entry["sheet"] = number
        tiles = (picture.recipe or {}).get("tiles") or []
        boxes = [{"picture": tile["picture"], "box": tile["box"]} for tile in tiles]
        listed.append({"id": number, "caption": picture.caption, "tiles": boxes})
    return Looked(
        pictures=[picture.image for picture in made],
        entries=entries,
        layers=_layer_notes(drawn, entries),
        sheets=listed,
    )


def show_result(
    job: Job,
    workspace: Workspace,
    tool: str,
    mode: str,
    sections: Sequence[str],
    *,
    positions_mm: Sequence[float] = (),
    zooms: Mapping[str, Sequence[float]] | None = None,
    highlight: Sequence[str] = (),
    resolution: int | None = None,
    images: Sequence[str] = (),
) -> Looked:
    """The pictures a change tool shows of what it wrote, drawn as ``look``
    draws *mode* and saved under *tool*: ``overlay`` (or ``section``) one per
    section, zoomed to its *zooms* window (fractions of the unzoomed picture),
    the *highlight* regions' borders thick; ``positioning`` *sections* and the
    atlas at *positions_mm*. *resolution* is each picture's long edge (None:
    the job's level), *images* the section image drawn. At most
    ``Job.picture_cap`` are shown, the rest ``not_shown``; a failure is
    ``failed``."""
    edge = max(int(resolution), MIN_RESOLUTION) if resolution else None
    positions = tuple(float(v) for v in positions_mm)
    requests = (
        [("", LookRequest(mode=mode, sections=tuple(sections), positions_mm=positions))]
        if mode == "positioning"
        else [
            (
                section,
                LookRequest(
                    mode=mode,
                    sections=(section,),
                    zoom=tuple(float(v) for v in (zooms or {}).get(section) or ()),
                    highlight=tuple(str(v) for v in highlight),
                    long_edge=edge,
                    images=tuple(str(v) for v in images),
                ),
            )
            for section in sections
        ]
    )
    drawn: list[Picture] = []
    failed: list[dict[str, Any]] = []
    for section, request in requests:
        named = {"id": section} if section else {}
        try:
            drawn += looks.look(workspace, job.state, request, store=job.deformations)
        except RefusedError as refusal:
            failed.append({**named, "error": refusal.code, "message": str(refusal)})
        except IMAGE_FAILURES as exc:
            message = f"{exc}; check the section file opens, then try again."
            failed.append({**named, "error": RefusalCode.IO_ERROR, "message": message})
    shown, rest = split_shown(job, drawn)
    arguments = {
        "mode": mode,
        "sections": list(sections),
        **({"positions_mm": list(positions)} if positions else {}),
    }
    return Looked(
        pictures=[picture.image for picture in shown],
        entries=save_pictures(job, workspace, tool, shown, arguments),
        not_shown=not_shown(rest, mode, verb=LOOK_TOOL),
        failed=failed,
    )


__all__ = [
    "LOOK_TOOL",
    "SHEET_MODE",
    "Looked",
    "look_pictures",
    "look_tool",
    "not_shown",
    "save_pictures",
    "show_result",
]
