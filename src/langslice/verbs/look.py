"""The ``look`` tool: its arguments made one look, drawn and shown."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from langslice.core.atlas.levels import OVERLAY_DEPTH
from langslice.core.pictures.options import Look
from langslice.job.looking.look import look_pictures, requested_edge
from langslice.job.run import as_list, pictured
from langslice.verbs.arguments import asked_angles

if TYPE_CHECKING:
    from langslice.job.run import Run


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
    ``verbs/descriptions/looking.py`` declares them); return its reply."""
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
