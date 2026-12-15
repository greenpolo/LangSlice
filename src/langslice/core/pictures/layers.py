"""A picture's saved layers: what the model saw, and where every pixel sits in the atlas.

A picture that shows an atlas plane is saved with layers on the SAME pixel
grid as the picture (caption band included, empty there), all computed from
its :class:`~langslice.core.pictures.frame.Frame` and its drawn parts:

- **labels**: the atlas structure id under every pixel (uint32: the larger
  Allen ids exceed 16 bits), nearest neighbour through the frame;
- **borders**: how much of each pixel the drawn atlas borders cover (uint8,
  0..255; the picture's own rasteriser at full strength);
- **frame**: a small JSON record: the frame itself, the atlas, the
  micrometres per pixel and ``pixel_to_atlas_um``, the 3x3 matrix taking a
  picture pixel ``[row, col, 1]`` to BrainGlobe atlas micrometres (atlas axis
  order; voxel ``i``'s centre at ``i * resolution``; pixel centres at
  integers).

No dense coordinate map is stored per picture (the largest layer by far);
:func:`coordinate_map` computes it from the frame record on demand, exactly
(a picture pixel is a point on one atlas plane).
"""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.atlas.sampling import ANNOTATION

if TYPE_CHECKING:
    from langslice.core.pictures.frame import Frame
    from langslice.core.pictures.picture import Picture


FRAME_FORMAT_VERSION = 2
CONVENTION = (
    "pixel_to_atlas_um maps a picture pixel [row, col, 1] (pixel centres at "
    "integers, row 0 at the top, caption band included) to BrainGlobe atlas "
    "micrometres in the atlas's own axis order (voxel i's centre at i * "
    "resolution_um); the labels layer is the atlas annotation through the "
    "same map, nearest neighbour; frame.section.pixel_to_render maps a "
    "content pixel [x, y, 1] to the section render's before any deformation."
)


def labels_layer(atlas: Any, frame: Frame, picture_size: tuple[int, int]) -> np.ndarray:
    """The atlas id under every pixel of a picture of *picture_size*, uint32."""
    if frame.atlas is None:
        raise ValueError("this picture shows no atlas plane")
    annotation = np.asarray(frame.atlas.on(atlas).sample(ANNOTATION)).astype(np.uint32)
    return frame.native_layer(annotation, picture_size)


def borders_layer(coverage: np.ndarray, frame: Frame, picture_size: tuple[int, int]) -> np.ndarray:
    """The drawn atlas borders' *coverage* (on the frame's content) at every
    pixel of a picture of *picture_size*, uint8."""
    width, height = picture_size
    out = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = frame.bounds
    out[y0:y1, x0:x1] = np.rint(coverage * 255.0).astype(np.uint8)
    return out


def atlas_facts(atlas: Any) -> dict[str, Any]:
    """The atlas as a frame record names it."""
    from langslice.core.space import atlas_space_context

    context = atlas_space_context(atlas)
    metadata = getattr(atlas, "metadata", None)
    version = metadata.get("version") if isinstance(metadata, dict) else None
    return {
        "name": context.atlas_name,
        "version": None if version is None else str(version),
        "orientation": context.orientation,
        "shape": [int(v) for v in context.shape],
        "resolution_um": [float(v) for v in context.resolution_um],
    }


def frame_record(atlas: Any, picture: Picture) -> dict[str, Any]:
    """The frame of a picture that shows an atlas plane, as plain JSON (see
    the module text)."""
    frame = picture.frame
    if frame is None or frame.atlas is None:
        raise ValueError("frame_record needs a picture that shows an atlas plane")
    return {
        "format_version": FRAME_FORMAT_VERSION,
        "atlas": atlas_facts(atlas),
        "picture_size": [int(v) for v in picture.image.size],
        "content_box": [int(v) for v in frame.bounds],
        "um_per_px": float(picture.um_per_px),
        "frame": frame.to_json(),
        "deformation": picture.deformation,
        "pixel_to_atlas_um": frame.pixel_to_atlas_um(atlas).tolist(),
        "convention": CONVENTION,
    }


def picture_layers(atlas: Any, picture: Picture) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """``(labels, borders, frame record)`` of one picture that shows an atlas
    plane and carries its borders part."""
    frame = picture.frame
    if frame is None or "borders" not in picture.parts:
        raise ValueError("picture_layers needs a picture with a frame and its borders")
    size = picture.image.size
    return (
        labels_layer(atlas, frame, size),
        borders_layer(picture.parts["borders"], frame, size),
        frame_record(atlas, picture),
    )


def coordinate_map(view: dict[str, Any] | str | os.PathLike[str]) -> np.ndarray:
    """Every picture pixel's atlas position, ``(rows, cols, 3)`` float32 µm.

    *view* is a saved picture's ``view.json`` (its record or its path). The
    channels are the atlas axes in the atlas's own order, BrainGlobe
    micrometres (voxel ``i``'s centre at ``i * resolution``); off the content
    (the caption band) is NaN. A picture shows one atlas plane, so the map is
    ``pixel_to_atlas_um`` applied to every pixel centre.
    """
    if isinstance(view, dict):
        record: dict[str, Any] = view
    else:
        with open(os.fspath(view), encoding="utf-8") as handle:
            record = json.load(handle)
    frame = record.get("frame", record)
    if not isinstance(frame, dict) or "pixel_to_atlas_um" not in frame:
        raise ValueError("This picture has no atlas frame (not a placement picture)")
    matrix = np.asarray(frame["pixel_to_atlas_um"], dtype=np.float64)
    width, height = (int(v) for v in frame["picture_size"])
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float64)
    out = np.tensordot(matrix[:, :2], np.stack([rows, cols]), axes=1) + matrix[:, 2][:, None, None]
    result = np.moveaxis(out, 0, -1).astype(np.float32)
    x0, y0, x1, y1 = (int(v) for v in frame["content_box"])
    outside = np.ones((height, width), dtype=bool)
    outside[y0:y1, x0:x1] = False
    result[outside] = np.nan
    return result
