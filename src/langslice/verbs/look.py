"""The ``look`` tool: its arguments made one look, drawn and shown."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from langslice.core.atlas.ontology import OVERLAY_DEPTH
from langslice.core.pictures.options import Look
from langslice.job.looking.look import look_pictures, requested_edge
from langslice.job.run import Run, as_list, pictured
from langslice.verbs.arguments import CuttingAngles, asked_angles

LookMode = Literal["section", "atlas", "overlay", "positioning", "planes"]
Warp = Literal["applied", "none"]


def look(
    run: Run,
    mode: LookMode,
    sections: Sequence[str] = (),
    positions_mm: Sequence[float] = (),
    images: Sequence[str] = (),
    atlas_layers: Sequence[str] = (),
    atlas_opacity: float = 0.5,
    warp: Warp = "applied",
    resolution: int = 0,
    layers: Sequence[str] = (),
    depth: int = OVERLAY_DEPTH,
    sheet: bool = False,
    cutting_angles: CuttingAngles | None = None,
) -> dict[str, object]:
    """Draw pictures of sections and/or the atlas. Writes nothing.

    Captions state positions, angles, scale, and section image; pictures are numbered for zoom
    and job.set_landmarks.

    Args:
      mode: "section" (oriented whole image), "atlas" (at positions_mm, or named sections'
        planes), "overlay" (registered section + atlas_layers), "positioning" (atlas above mm
        ruler, sections below), "planes" (one section beside the atlas at each of positions_mm,
        all at one scale, to choose its depth and angles).
      sections: Filenames (extension optional; empty=all).
      positions_mm: Atlas mm along slicing axis ("atlas"/"positioning"/"planes", <=15 for
        planes).
      images: Image name (gray), or <=6 raw channels (colour); empty="preprocessed".
      atlas_layers: Atlas images and/or "borders"; empty="borders" (overlay) or "template"
        (atlas/positioning).
      atlas_opacity: 0-1 atlas opacity in "overlay".
      warp: "applied" (with deformation) or "none" (linear only).
      resolution: Long edge px (0=default).
      layers: Layer names (see status) or ["all"], on section/overlay.
      depth: Atlas ontology depth for "borders" (0=root; larger=finer).
      sheet: Tile pictures into sheets of up to 16 (each still saved and numbered; zoom on a
        sheet zooms that tile's picture).
      cutting_angles: Preview tilt for "atlas" with positions_mm, or "planes" (omitted key keeps
        stack's or the section's).

    Returns: The pictures drawn: in a script all of them (with sheet, the sheets plus the tiled
      list); over MCP up to 4, the rest in not_shown.
    """
    edge, note = requested_edge(run, resolution)
    request = Look(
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
