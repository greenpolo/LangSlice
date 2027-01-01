"""A script's pictures (``job.pictures``): planes, sheets and pictures saved; and the overlay of
``Section.overlay``, as it stands or with a registration drawn and not written."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image
from pydantic import ValidationError

from langslice.core.atlas.ontology import OVERLAY_DEPTH, ontology_of
from langslice.core.atlas.planes import ANNOTATION
from langslice.core.jsonable import to_jsonable
from langslice.core.pictures import look as looks
from langslice.core.pictures import sheet as sheets
from langslice.core.pictures.captions import caption
from langslice.core.pictures.picture import Picture, as_picture
from langslice.core.pictures.requests import OverlayRequest, PlanesRequest, refused
from langslice.core.refusal import RefusedError
from langslice.core.stack.deformation import DeformationRef
from langslice.core.stack.record_store import RecordStore
from langslice.job.registration import AffineFit, FieldFit, Move

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas
    from langslice.core.stack.stack import Stack
    from langslice.job.registration import Registration
    from langslice.job.section import Reach, Section

Drawn = Picture | Image.Image | np.ndarray
NOT_WRITTEN = "NOT written"
UNWRITTEN_CAPTION = "registration: {what} drawn as it would be written, NOT written"
LABEL_BORDER_RGB = (255.0, 230.0, 60.0)
LABEL_BORDER_ALPHA = 0.9


def _captioned(picture: Picture, text: str, sections: Sequence[object] = ()) -> Picture:
    """*picture* with *text* in a caption band, showing *sections* (none: its own)."""
    named = tuple(str(name) for name in sections) or picture.sections
    return replace(
        picture.unsaved(caption(picture.image, text)),
        sections=named,
        mode=picture.mode or ("script" if named else None),
        caption=f"{text}: {picture.caption}" if picture.caption else text,
    )


def _applied(
    state: Stack, store: RecordStore, registration: Registration
) -> tuple[Stack, RecordStore]:
    """A copy of *state* with *registration* applied, and the store that holds its deformation."""
    state = copy.deepcopy(state)
    held = next(record for record in state.slices if record.id == registration.id)
    if isinstance(registration, FieldFit):
        warp = registration.warp
        store = RecordStore(store.folder_of)
        store.put(warp.key, warp.record)
        held.deformation = DeformationRef(
            key=warp.key, linear_key=warp.linear_key, steps=(warp.step,)
        )
        return state, store
    if isinstance(registration, AffineFit):
        held.transform = registration.transform
    if registration.position_mm is not None:
        held.position_mm = float(registration.position_mm)
    if registration.angles is not None:
        held.angles = registration.angles
    held.deformation = None
    return state, store


def overlay_picture(
    reach: Reach,
    section: str,
    registration: Registration | None,
    resolution: int | None,
    look: dict[str, Any] | None = None,
) -> Picture:
    """The overlay ``look`` draws of *section*, as it stands or with *registration* applied;
    *look* holds the overlay's other fields (:class:`OverlayRequest`)."""
    match registration:
        case None:
            what = ""
        case Move():
            what = "position_mm" if registration.angles is None else "position_mm, angles"
        case AffineFit():
            named = ["transform"] + ["position_mm"] * (registration.position_mm is not None)
            what = ", ".join(named + ["angles"] * (registration.angles is not None))
        case FieldFit():
            what = "deformation"
    record = reach.records.get(section)
    state, store = reach.run.state, reach.run.job.deformations
    edge = int(resolution) if resolution else None
    try:
        request = OverlayRequest.model_validate(
            {**(look or {}), "section": record.id, "long_edge": edge}
        )
    except ValidationError as error:
        raise refused(error) from None
    if registration is not None:
        if registration.id != record.id:
            raise RefusedError(f"the registration is {registration.id}'s, not {record.id}'s")
        state, store = _applied(state, store, registration)
    picture = looks.look(reach.run.workspace, state, request, store=store).unsaved()
    if not what:
        return picture
    frame = None if isinstance(registration, FieldFit) else picture.frame
    return replace(picture, recipe=None, frame=frame, unwritten=what)


class Pictures:
    """The job's pictures (``job.pictures``): planes, several pictures on one sheet, pictures
    saved."""

    def __init__(self, reach: Reach) -> None:
        self._run = reach.run
        self._records = reach.records

    def planes(
        self,
        section: object,
        *,
        positions_mm: Sequence[float],
        angles: Sequence[float] | Sequence[Sequence[float]] | None = None,
        resolution: int | None = None,
    ) -> list[Picture]:
        """*section* beside the atlas at each of *positions_mm* (at most 15), all at one scale
        with the section at its registered size (``look`` mode ``planes``): one picture per
        ``(pitch_deg, yaw_deg)`` in *angles* (one pair, several, or None: the section's own).
        Not saved (:meth:`show` saves them)."""
        name = self._records.get(getattr(section, "id", section)).id
        pairs: list[tuple[float, float] | None] = [None]
        if angles is not None:
            table = np.asarray(angles, dtype=np.float64)
            table = table[None, :] if table.ndim == 1 else table
            if table.ndim != 2 or table.shape[1] != 2 or not len(table):
                raise RefusedError("angles is one (pitch_deg, yaw_deg) pair or a list of them")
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
            made.append(looks.look(self._run.workspace, self._run.state, request).unsaved())
        return made

    def sheets(
        self,
        tiles: Sequence[Drawn],
        *,
        labels: Sequence[str] = (),
        title: str = "",
        long_edge: int | None = None,
        per_sheet: int | None = None,
        columns: int | None = None,
    ) -> list[Picture]:
        """Any number of pictures as :meth:`sheet` pages of *per_sheet* (None:
        :data:`~langslice.core.pictures.sheet.MAX_TILES`) each, in order, each page's title
        saying which of how many it is: ``job.pictures.show(job.pictures.sheets(pictures))``."""
        if not tiles:
            raise RefusedError("sheets needs at least one picture")
        size = sheets.MAX_TILES if per_sheet is None else max(1, int(per_sheet))
        names = [str(label) for label in labels]
        pages = range(0, len(tiles), size)
        heading = title or f"{len(tiles)} pictures"
        return [
            self.sheet(
                list(tiles[start : start + size]),
                labels=names[start : start + size],
                title=f"{heading}, page {page} of {len(pages)}" if len(pages) > 1 else heading,
                long_edge=long_edge,
                columns=columns,
            )
            for page, start in enumerate(pages, start=1)
        ]

    def sheet(
        self,
        tiles: Sequence[Drawn],
        *,
        labels: Sequence[str] = (),
        title: str = "",
        long_edge: int | None = None,
        columns: int | None = None,
    ) -> Picture:
        """*tiles* (pictures, PIL images, or arrays: ``uint8`` as they are, a mask white on
        black, other numbers stretched) scaled down whole into one picture, each under its label
        from *labels* (a saved one with its number); *title* captions it, *long_edge* bounds it
        (None: the largest picture this job shows), *columns* (None: closest to square). Not
        saved: :meth:`show` saves it. ``RefusedError`` for no tiles."""
        if not tiles:
            raise RefusedError("a sheet tiles at least one picture")
        names = [str(label) for label in labels]
        made: list[sheets.Tile] = []
        sections: dict[str, None] = {}
        unwritten = False
        for place, tile in enumerate(tiles):
            picture = as_picture(tile)
            if picture.number is None:
                sections.update(dict.fromkeys(picture.sections))
                unwritten = unwritten or bool(picture.unwritten)
            label = names[place] if place < len(names) else ""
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
            unwritten="registrations" if unwritten else "",
        )

    def show(
        self,
        pictures: Drawn | Sequence[Drawn],
        *,
        caption: str = "",
        sections: Sequence[object] = (),
    ) -> list[Picture]:
        """Save *pictures* (one or several pictures, PIL images or arrays) as numbered pictures
        of the job, as the tool ``script``, written before this returns: each comes back with
        its ``path`` and the ``number`` ``set_landmarks`` names. *caption* adds a caption band
        to each; *sections* (filenames) says what a picture of your own shows. A registration's
        picture says in a band that it is NOT written; a saved picture comes back as it is."""
        one = isinstance(pictures, (Picture, Image.Image, np.ndarray))
        given = [as_picture(item) for item in ([pictures] if one else pictures)]
        ready: list[Picture] = []
        for item in given:
            picture = item
            if picture.number is None and caption:
                picture = _captioned(picture, caption, sections)
            elif picture.number is None and sections:
                named = tuple(str(name) for name in sections)
                picture = replace(picture, sections=named, mode=picture.mode or "script")
            if picture.number is None and picture.unwritten and NOT_WRITTEN not in picture.caption:
                picture = _captioned(picture, UNWRITTEN_CAPTION.format(what=picture.unwritten))
            ready.append(picture)
        fresh = [picture for picture in ready if picture.number is None]
        if not fresh:
            return ready
        arguments: dict[str, Any] = {
            "sections": list(dict.fromkeys(name for held in fresh for name in held.sections))
        }
        unwritten = [held.unwritten for held in fresh if held.unwritten]
        if unwritten:
            arguments["unwritten"] = unwritten[0]
        saved = self._run.job.views.write(
            tool="script", pictures=fresh, arguments=to_jsonable(arguments)
        )
        landed = iter(saved)
        return [picture if picture.number is not None else next(landed) for picture in ready]


def _at_depth(atlas: BrainAtlas, labels: np.ndarray, depth: int | None) -> np.ndarray:
    """*labels* (atlas ids) each as its ancestor at *depth* (None: the overlay's), or itself
    where it is that coarse already."""
    tree = ontology_of(atlas)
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
    """*section*'s own pixels, unwarped, with the borders (yellow) where the atlas regions at
    *depth* meet through its registration (or *registration*): ``Section.overlay(space=
    "section")``."""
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
    edge = np.zeros(grouped.shape, dtype=bool)
    edge[:, :-1] |= grouped[:, :-1] != grouped[:, 1:]
    edge[:-1, :] |= grouped[:-1, :] != grouped[1:, :]
    pixels = np.asarray(Image.fromarray(raster.array).convert("RGB"), dtype=np.float32).copy()
    ink = np.asarray(LABEL_BORDER_RGB, dtype=np.float32)
    pixels[edge] = pixels[edge] * (1.0 - LABEL_BORDER_ALPHA) + ink * LABEL_BORDER_ALPHA
    drawn = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8), mode="RGB")
    said = f"{section.id}: the section as imaged, atlas borders through its registration"
    if registration is not None:
        said = (
            f"{section.id}: the section as imaged, atlas borders through a registration, "
            f"{NOT_WRITTEN}"
        )
    return Picture(
        caption(drawn, said),
        caption=said,
        sections=(section.id,),
        mode="section_space",
        unwritten="registration" if registration is not None else "",
    )
