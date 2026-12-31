"""The pictures of a script's context (``job.pictures``): what ``look``
draws with a registration applied, several pictures on one sheet, and pictures saved.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image
from pydantic import ValidationError

from langslice.core.jsonable import to_jsonable
from langslice.core.pictures.picture import Picture
from langslice.core.pictures.requests import OverlayRequest, PlanesRequest, refused
from langslice.core.refusal import RefusedError
from langslice.job.caller import SCRIPT_CALLER
from langslice.job.picture import as_picture, saved
from langslice.job.registration import drawn_reference

if TYPE_CHECKING:
    from langslice.job.changing.warps import MappedWarp
    from langslice.job.registration import Registration
    from langslice.job.section import Reach, Section

UNWRITTEN_CAPTION = "registration: {what} drawn as it would be written, NOT written"
NOT_WRITTEN = "NOT written"
SNAPSHOT_RENDERER = "transport_snapshot"


def pictures_of(
    draw: Callable[[], list[Picture]],
    *,
    unwritten: str = "",
    framed: bool = True,
) -> list[Picture]:
    """The pictures *draw* makes, as a tool's door and :meth:`Pictures.show` save them."""
    made: list[Picture] = []
    for shown in draw():
        if unwritten:
            shown = replace(
                shown,
                noted={**shown.noted, "registrations": {}},
                recipe={"renderer": SNAPSHOT_RENDERER, "args": {}, "unwritten": unwritten},
            )
        if not framed:
            shown = replace(shown, frame=None, parts={})
        made.append(shown.unsaved())
    return made


def captioned(picture: Picture, text: str, sections: Sequence[object] = ()) -> Picture:
    """*picture* with *text* in a caption band, keeping its frame, caption and *sections*."""
    from langslice.core.pictures.captions import caption

    image = caption(picture.image, text)
    named = tuple(str(name) for name in sections) or picture.sections
    return replace(
        picture.unsaved(image),
        sections=named,
        mode=picture.mode or ("script" if named else None),
        caption=f"{text}: {picture.caption}" if picture.caption else text,
    )


def overlay_picture(
    reach: Reach,
    section: str,
    registration: Registration | None,
    resolution: int | None,
    look: dict[str, Any] | None = None,
) -> Picture:
    """The overlay ``look`` draws of *section*, as it stands or with *registration* applied;
    *look* holds the overlay's other fields (:class:`OverlayRequest`)."""
    warped = registration is not None and registration.full_map is not None
    what = ""
    if registration is not None:
        parts = {
            "transform": registration.transform,
            "position_mm": registration.plane_mm,
            "angles": registration.at_angles,
        }
        named = [name for name, value in parts.items() if value is not None]
        what = "deformation" if warped else ", ".join(named) or "nothing"
    return pictures_of(
        lambda: [_overlay(reach, section, registration, resolution, dict(look or {}))],
        unwritten=what,
        framed=not warped,
    )[0]


def _overlay(
    reach: Reach,
    section: str,
    registration: Registration | None,
    resolution: int | None,
    look: dict[str, Any],
) -> Picture:
    from langslice.core.pictures import look as looks

    record = reach.records.get(section)
    state = reach.run.state
    store = reach.run.job.deformations
    try:
        request = OverlayRequest.model_validate(
            {**look, "section": record.id, "long_edge": int(resolution) if resolution else None}
        )
    except ValidationError as error:
        raise refused(error) from None
    if registration is not None:
        if registration.id != record.id:
            raise RefusedError(
                f"the registration is {registration.id}'s, not {record.id}'s",
            )
        state = copy.deepcopy(state)
        held = state.by_id(record.id)
        assert held is not None
        warp, transform = registration.warp, registration.transform
        if warp is not None:
            store = _drawn_store(reach, warp)
            held.deformation = drawn_reference(warp)
        else:
            if transform is not None:
                held.transform = transform
            if registration.plane_mm is not None:
                held.position_mm = float(registration.plane_mm)
            if registration.at_angles is not None:
                held.angles = registration.at_angles
            held.deformation = None
    return looks.look(reach.run.workspace, state, request, store=store)


def _drawn_store(reach: Reach, warp: MappedWarp) -> Any:
    from langslice.core.stack.record_store import RecordStore

    held = reach.run.job.deformations
    store = RecordStore(root=held.root, folder_of=held.folder_of)
    store.put(warp.key, warp.record)
    return store


def _several(pictures: Any) -> list[Any]:
    if isinstance(pictures, (Picture, Image.Image)) or hasattr(pictures, "shape"):
        return [pictures]
    return list(pictures)


class Pictures:
    """The job's pictures: planes, captions, several pictures on one sheet, pictures saved at
    once (``job.pictures``).
    """

    def __init__(self, reach: Reach) -> None:
        self._run = reach.run
        self._call = reach.call
        self._records = reach.records

    def planes(
        self,
        section: object,
        *,
        positions_mm: Sequence[float],
        angles: Any = None,
        resolution: int | None = None,
    ) -> list[Picture]:
        """*section* beside the atlas plane at each of *positions_mm*, every tile at one
        scale with the section at its registered size (``look`` mode ``planes``): one
        picture per pair of cutting angles in *angles* (one ``(pitch_deg, yaw_deg)``,
        several, or None for the section's own), at most 15 positions each. Not saved
        (:meth:`show` saves them).
        """
        from langslice.core.pictures import look as looks

        name = self._records.get(getattr(section, "id", section)).id
        pairs: list[tuple[float, float] | None] = [None]
        if angles is not None:
            table = np.asarray(angles, dtype=np.float64)
            table = table[None, :] if table.ndim == 1 else table
            if table.ndim != 2 or table.shape[1] != 2 or not len(table):
                raise RefusedError(
                    "angles is one (pitch_deg, yaw_deg) pair or a list of them",
                )
            pairs = [(float(pitch), float(yaw)) for pitch, yaw in table]
        made: list[Picture] = []
        for pair in pairs:
            try:
                request = PlanesRequest(
                    section=name,
                    positions_mm=tuple(float(value) for value in positions_mm),
                    long_edge=int(resolution) if resolution else None,
                    cutting_angles=pair,
                )
            except ValidationError as error:
                raise refused(error) from None
            made += pictures_of(
                lambda request=request: [looks.look(self._run.workspace, self._run.state, request)]
            )
        return made

    def caption(self, picture: Any, text: str, *, sections: Sequence[object] = ()) -> Picture:
        """*picture* (a :class:`~langslice.job.picture.Picture`, or a PIL image or array of
        your own) with *text* in a caption band below it: pictures reach a model as bare
        attachments, so what one shows is said in the picture, and in the caption its entry
        in the reply's ``pictures`` carries. The captioned picture keeps what *picture*
        shows (a ``section.overlay``'s section and frame), or shows *sections*
        (filenames) for a picture of the caller's own: its saved index line names them.
        """
        return captioned(as_picture(picture), text, sections)

    def sheets(
        self,
        tiles: Sequence[Any],
        *,
        labels: Sequence[str] = (),
        title: str = "",
        long_edge: int | None = None,
        per_sheet: int | None = None,
        columns: int | None = None,
    ) -> list[Picture]:
        """Any number of pictures as :meth:`sheet` pages of *per_sheet* each (None:
        :data:`langslice.core.pictures.sheet.MAX_TILES`), in order, *columns* as
        :meth:`sheet` takes it, each page's title saying which part of how many it is:
        ``job.pictures.show(job.pictures.sheets(pictures))`` saves them all.
        """
        from langslice.core.pictures import sheet as sheets

        if not tiles:
            raise RefusedError("sheets needs at least one picture")
        size = sheets.MAX_TILES if per_sheet is None else max(1, int(per_sheet))
        names = [str(label) for label in labels]
        pages = range(0, len(tiles), size)
        made: list[Picture] = []
        for page, start in enumerate(pages, start=1):
            heading = title or f"{len(tiles)} pictures"
            made.append(
                self.sheet(
                    list(tiles[start : start + size]),
                    labels=names[start : start + size],
                    title=f"{heading}, page {page} of {len(pages)}" if len(pages) > 1 else heading,
                    long_edge=long_edge,
                    columns=columns,
                )
            )
        return made

    def sheet(
        self,
        tiles: Sequence[Any],
        *,
        labels: Sequence[str] = (),
        title: str = "",
        long_edge: int | None = None,
        columns: int | None = None,
    ) -> Picture:
        """Several pictures tiled into one, each scaled down whole under a header with its
        label: one picture to look at for a section against candidate planes, the atlas at
        several depths, or a stack at a glance.

        *tiles* are pictures (``section.overlay``'s, a reply's, saved ones), PIL images, or
        arrays (``uint8`` gray or RGB as they are, a mask white on black, other numbers
        stretched), as many as you like (each is smaller the more there are). *labels*
        names them in order; *title* captions the sheet; *long_edge* bounds it (None: the
        largest picture this job shows); *columns* sets the columns (None: the sheet
        closest to square). A tile that is a saved picture is headed with its number. A sheet
        that holds a registration's picture says in its caption that registrations are not
        written. Nothing is saved here:
        a tool returns the sheet, :meth:`show` saves it at once. ``RefusedError`` for no tiles.
        """
        from langslice.core.pictures import sheet as sheets

        if not tiles:
            raise RefusedError("a sheet tiles at least one picture")
        names = [str(label) for label in labels]
        made: list[sheets.Tile] = []
        sections: dict[str, None] = {}
        unwritten = False
        for place, tile in enumerate(tiles):
            label = names[place] if place < len(names) else ""
            picture = as_picture(tile)
            if picture.number is None:
                sections.update(dict.fromkeys(picture.sections))
                unwritten = unwritten or picture.noted.get("registrations") == {}
            made.append(sheets.Tile(picture.image, picture.number, label))
        edge = int(long_edge) if long_edge else int(self._run.max_view_edge)
        heading = title or f"sheet of {len(made)} pictures"
        if unwritten:
            heading += f"; registrations drawn as they would be written, {NOT_WRITTEN}"
        tiled = sheets.tile(made, edge, title=heading, columns=columns)
        said = f"{heading}: each picture scaled to {tiled.scale:.2f} of its size"
        if any(names):
            said += ": " + "; ".join(name for name in names if name)
        return Picture(
            tiled.image,
            sections=tuple(sections),
            mode=sheets.RENDERER,
            caption=said,
            noted={"registrations": {}} if unwritten else {},
        )

    def masks(self, section: Any, mask: Any = None, atlas_mask: Any = None) -> Picture:
        """*section* hatched outside *mask* (a section mask on its fixed image grid) beside its
        native atlas plane hatched outside *atlas_mask* (a bool array on that plane), so the
        two can be seen to match; not saved (:meth:`show` saves it).
        """
        from langslice.job.masks import masks_picture

        return masks_picture(section, mask, atlas_mask)

    def show(
        self,
        pictures: Any,
        *,
        caption: str = "",
        sections: Sequence[object] = (),
    ) -> list[Picture]:
        """Save *pictures* (one, or several; a picture, a PIL image or an array each) as
        numbered pictures of the job, written before this returns: each comes back saved,
        its ``path`` the file to open and its ``number`` what ``set_landmarks`` names.

        A picture drawn by the job (``section.overlay``, :meth:`planes`, :meth:`sheet`,
        :meth:`caption`) is saved with what it shows, as ``look`` saves its
        own: its sections, its frame for a placement picture, and for a registration
        no registration and a caption band saying it is NOT written. *caption* adds a
        caption band to each first; *sections* (filenames) says which sections a picture of
        your own shows. A picture that is saved already comes back as it is.

        A script's pictures are saved as the tool ``script``.
        """
        from langslice.job.views import captured

        given = [as_picture(item) for item in _several(pictures)]
        ready: list[Picture] = []
        for picture in given:
            if picture.number is not None:
                ready.append(picture)
                continue
            if caption:
                picture = captioned(picture, caption, sections)
            elif sections:
                named = tuple(str(name) for name in sections)
                picture = replace(picture, sections=named, mode=picture.mode or "script")
            unwritten = None if picture.recipe is None else picture.recipe.get("unwritten")
            if unwritten and NOT_WRITTEN not in picture.caption:
                picture = captioned(picture, UNWRITTEN_CAPTION.format(what=unwritten))
            ready.append(picture)
        fresh = [picture for picture in ready if picture.number is None]
        if not fresh:
            return ready
        registrations = [
            held.recipe["unwritten"]
            for held in fresh
            if held.recipe is not None and held.recipe.get("unwritten")
        ]
        arguments: dict[str, Any] = {
            "sections": list(dict.fromkeys(name for held in fresh for name in held.sections))
        }
        if registrations:
            arguments["unwritten"] = registrations[0]
        job, workspace = self._run.job, self._run.workspace
        with captured() as queued:
            with job.views.shown(SCRIPT_CALLER, atlas_of=lambda: workspace.atlas) as shown:
                shown.show(fresh, arguments=to_jsonable(arguments), call_id=self._call.id)
        job.views.flush()
        captions = [*shown.captions, *([None] * len(fresh))]
        folders = {item.name: item.folder for item in queued}
        landed = iter(
            saved(picture, name, folders[name], captions[place])
            for place, (picture, name) in enumerate(zip(fresh, shown.names, strict=False))
        )
        return [
            picture if picture.number is not None else next(landed, picture) for picture in ready
        ]


def _at_depth(atlas: Any, labels: np.ndarray, depth: int | None) -> np.ndarray:
    """*labels* (atlas ids) each as its ancestor at *depth* (None: the overlay's), or itself
    where it is that coarse already."""
    from langslice.core.atlas.levels import OVERLAY_DEPTH
    from langslice.core.atlas.regions import RegionSet

    tree = RegionSet.of(atlas, ["root"]).ontology
    level = OVERLAY_DEPTH if depth is None else int(depth)
    found = np.unique(labels)
    groups = np.zeros(found.shape, dtype=np.int64)
    for place, region in enumerate(found.tolist()):
        own = tree.depth.get(int(region))
        above = [up for up in tree.ancestors(int(region)) if tree.depth[up] == level]
        groups[place] = above[0] if own is not None and own > level and above else region
    return groups[np.searchsorted(found, labels)]


def section_overlay(
    section: Section,
    registration: Registration | None,
    resolution: int | None,
    *,
    image: str | None = None,
    images: Sequence[str] | None = None,
    depth: int | None = None,
) -> Picture:
    """*section*'s own pixels, unwarped, with the atlas borders its registration (or
    *registration*) puts on them (``Section.overlay(space="section")``): where the regions at
    *depth* meet.
    """
    from langslice.core.atlas.sampling import ANNOTATION
    from langslice.core.pictures.captions import caption
    from langslice.core.pictures.lines import with_borders

    raster = section.raster(
        image, images=images, long_edge=None if resolution is None else int(resolution)
    )
    height, width = raster.array.shape[:2]
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float64)
    native = section.transform_points(
        np.stack([cols, rows], axis=-1), src=raster, dst="native", registration=registration
    )
    plane = section.plane_of(registration)
    labels = np.asarray(plane.sample(ANNOTATION, xy=native, order=0)).reshape(height, width)
    grouped = _at_depth(section.reach.run.workspace.atlas, labels, depth)
    drawn_image = with_borders(Image.fromarray(raster.array), grouped)
    said = f"{section.id}: the section as imaged, atlas borders through its registration"
    if registration is not None:
        said = (
            f"{section.id}: the section as imaged, atlas borders through a registration, "
            f"{NOT_WRITTEN}"
        )
    return Picture(
        caption(drawn_image, said),
        caption=said,
        sections=(section.id,),
        mode="section_space",
        noted={"registrations": {}} if registration is not None else {},
    )
