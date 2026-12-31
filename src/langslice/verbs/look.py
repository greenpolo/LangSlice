"""The ``look`` tool: its arguments made one request per picture, drawn and shown."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from langslice.core.atlas.ontology import OVERLAY_DEPTH
from langslice.core.jsonable import JsonValue
from langslice.job.looking.look import LookMode, look_pictures, look_requests, requested_edge
from langslice.job.run import Run, as_list, pictured
from langslice.verbs.arguments import CuttingAngles, asked_angles

Warp = Literal["applied", "none"]
DEFAULT_ATLAS_OPACITY = 0.5


def look(
    run: Run,
    mode: LookMode,
    sections: Sequence[str] = (),
    positions_mm: Sequence[float] = (),
    images: Sequence[str] = (),
    atlas_layers: Sequence[str] = (),
    atlas_opacity: float = DEFAULT_ATLAS_OPACITY,
    warp: Warp = "applied",
    resolution: int = 0,
    depth: int = OVERLAY_DEPTH,
    cutting_angles: CuttingAngles | None = None,
    zoom: Sequence[float] = (),
    region: str = "",
) -> dict[str, object]:
    """Draw pictures of sections and/or the atlas. Writes nothing.

    Captions state positions, angles, scale, and section image; pictures are numbered for
    job.set_landmarks.

    Args:
      mode: "section" (oriented whole image), "atlas" (at positions_mm, or named sections'
        planes), "overlay" (registered section + atlas_layers), "planes" (one section beside
        the atlas at each of positions_mm, all at one scale, to choose its depth and angles).
      sections: Filenames (extension optional; empty=all).
      positions_mm: Atlas mm along slicing axis ("atlas"/"planes", <=15 for planes).
      images: Image name (gray), or <=6 raw channels (colour); empty="preprocessed".
      atlas_layers: Atlas images and/or "borders"; empty="borders" (overlay) or "template"
        (atlas).
      atlas_opacity: 0-1 atlas opacity in "overlay".
      warp: "applied" (with deformation) or "none" (linear only).
      resolution: Long edge px (0=default).
      depth: Atlas ontology depth for "borders" (0=root; larger=finer).
      cutting_angles: Preview tilt for "atlas" with positions_mm, or "planes" (omitted key keeps
        stack's or the section's).
      zoom: [x0, y0, x1, y1] in pixels of this look's picture unzoomed (same mode, section or
        position and resolution), from its top-left: that box drawn again at more detail, from
        the image file where it can be. One section (atlas: one position). Zoom or region.
      region: Atlas acronym/id on one overlay (descendants included; "X:left"/"X:right" = one
        hemisphere of the animal; "X:shown_left"/"X:shown_right" or "X:shown_top"/
        "X:shown_bottom" = that half as the picture shows it): its whole extent, only its
        border drawn.

    Returns: The pictures drawn: in a script all of them; over MCP up to 4, the rest in
      not_shown.
    """
    edge, note = requested_edge(run, resolution)
    given: dict[str, Any] = {
        "positions_mm": tuple(float(value) for value in as_list(positions_mm)),
        "images": tuple(str(name) for name in as_list(images)),
        "atlas_layers": tuple(str(name) for name in as_list(atlas_layers)),
        "atlas_opacity": atlas_opacity,
        "warp": warp,
        "depth": depth,
        "cutting_angles": asked_angles(run.job.state, cutting_angles),
        "zoom": tuple(float(value) for value in as_list(zoom)),
        "region": str(region or "").strip(),
    }
    defaults: dict[str, Any] = {
        "positions_mm": (),
        "images": (),
        "atlas_layers": (),
        "atlas_opacity": DEFAULT_ATLAS_OPACITY,
        "warp": "applied",
        "depth": OVERLAY_DEPTH,
        "cutting_angles": None,
        "zoom": (),
        "region": "",
    }
    fields = {key: value for key, value in given.items() if value != defaults[key]}
    names = [str(name) for name in as_list(sections)]
    requests = look_requests(run.job, mode, names, {**fields, "long_edge": edge})
    arguments: dict[str, JsonValue] = {"mode": mode, "sections": list(names)}
    for key in ("positions_mm", "zoom"):
        if key in fields:
            arguments[key] = list(fields[key])
    if "region" in fields:
        arguments["region"] = fields["region"]
    looked = look_pictures(
        run.job,
        run.workspace,
        requests,
        arguments,
        zoom=fields.get("zoom", ()),
        region=fields.get("region", ""),
    )
    reply: dict[str, object] = {"status": "ok"}
    if note:
        reply["resolution_note"] = note
    return pictured(reply, looked)
