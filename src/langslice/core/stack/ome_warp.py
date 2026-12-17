"""A deformable record's arrays as an OME-Zarr 0.6 scene (``warp.ome.zarr``).

The record's folder holds ``record.json`` (its metadata, written last) and this
Zarr v3 store. The root group's ``ome.scene`` names the coordinate systems
``section``, ``placed_atlas`` and ``atlas`` and the transformations between
them, so other programs can read the fields; LangSlice reads only the arrays.
Fields are kept at float16 precision, which :func:`at_storage_precision` applies.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from langslice.core.stack.record_fields import EngineStep
from langslice.runtime.files import remove_tree

if TYPE_CHECKING:
    from langslice.core.stack.deformable_record import DeformableRecord

WARP_STORE = "warp.ome.zarr"
OME_VERSION = "0.6"
FIELD_DTYPE = np.float16
STEP_DTYPE = np.float32
FIELD_GROUP = "coordinateTransformations/field"
INVERSE_GROUP = "coordinateTransformations/inverse_field"
STEP_GROUP = "coordinateTransformations/step_field"
STEP_INVERSE_GROUP = "coordinateTransformations/step_inverse_field"
FIELD_GROUPS = {
    "field_mm": FIELD_GROUP,
    "inverse_field_mm": INVERSE_GROUP,
    "step_field_mm": STEP_GROUP,
    "step_inverse_field_mm": STEP_INVERSE_GROUP,
}
IMAGE_GROUPS = {
    "labels": "warped_labels",
    "footprint": "footprint",
    "left_out": "left_out",
    "weights": "weights",
}
LEVEL = "s0"
SECTION, PLACED, ATLAS = "section", "placed_atlas", "atlas"
BLOSC_LEVEL = 5

_AXIS_RUNS = {
    "a": "anterior to posterior",
    "p": "posterior to anterior",
    "s": "superior to inferior",
    "i": "inferior to superior",
    "r": "right to left",
    "l": "left to right",
}


def at_storage_precision(field_mm: np.ndarray) -> np.ndarray:
    """*field_mm* as the store keeps it: rounded to float16, as float32."""
    return np.asarray(field_mm).astype(FIELD_DTYPE).astype(np.float32)


def _plane_axes(unit: str) -> list[dict[str, Any]]:
    return [
        {"name": "y", "type": "space", "unit": unit},
        {"name": "x", "type": "space", "unit": unit},
    ]


def _system(name: str, axes: list[dict[str, Any]]) -> dict[str, Any]:
    return {"name": name, "axes": axes}


def _atlas_axes(orientation: str) -> list[dict[str, Any]]:
    axes = []
    for index in range(3):
        axis: dict[str, Any] = {"name": f"axis{index}", "type": "space", "unit": "micrometer"}
        letter = orientation[index] if len(orientation) == 3 else ""
        if letter in _AXIS_RUNS:
            axis["longName"] = f"atlas volume axis {index}, {_AXIS_RUNS[letter]}"
        axes.append(axis)
    return axes


def _yx(matrix_xy: np.ndarray) -> list[list[float]]:
    """A 2-D affine on ``[x, y, 1]`` (3x3) as the spec's ``(y, x)`` affine rows."""
    swap = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return (swap @ matrix_xy @ swap)[:2].tolist()


def _to_volume_yx(native_to_volume: np.ndarray) -> list[list[float]]:
    """``volume_index = M @ [nx, ny, 1]`` as the spec's affine on ``(y, x)``."""
    m = np.asarray(native_to_volume, dtype=np.float64)
    return np.stack([m[:, 1], m[:, 0], m[:, 2]], axis=1).tolist()


def _image_attributes(
    name: str, system: dict[str, Any], scale: list[float], *, origin: list[float] | None = None
) -> dict[str, Any]:
    to_system = {"input": {"path": LEVEL}, "output": {"name": system["name"]}}
    placing = {"type": "scale", "scale": scale, **to_system}
    if origin is not None:
        steps = [{"type": "scale", "scale": scale}, {"type": "translation", "translation": origin}]
        placing = {"type": "sequence", "transformations": steps, **to_system}
    return {
        "ome": {
            "version": OME_VERSION,
            "multiscales": [
                {
                    "name": name,
                    "type": "none",
                    "metadata": {"description": "a single full-resolution level"},
                    "coordinateSystems": [system],
                    "datasets": [{"path": LEVEL, "coordinateTransformations": [placing]}],
                }
            ],
        }
    }


def _field_attributes(
    name: str, frame: str, mm: float, *, step: EngineStep | None = None
) -> dict[str, Any]:
    axes = [{"name": "c", "type": "displacement", "discrete": True}, *_plane_axes("millimeter")]
    if step is None:
        return _image_attributes(name, _system(frame, axes), [1.0, mm, mm])
    spacing_x, spacing_y = step.spacing_mm
    origin_x, origin_y = step.origin_mm
    return _image_attributes(
        name, _system(frame, axes), [1.0, spacing_y, spacing_x], origin=[0.0, origin_y, origin_x]
    )


def scene_attributes(record: DeformableRecord, images: list[str]) -> dict[str, Any]:
    """The root group's attributes (the ``ome.scene``); *images* are the image groups written."""
    mm = float(record.mm_per_px)
    groups = _whole_map_groups(record)
    deformation = []
    if groups is not None:
        forward = {
            "type": "displacements",
            "path": groups[0],
            "interpolation": "linear",
            "name": "section to placed atlas",
        }
        warp: dict[str, Any] = forward
        if groups[1] is not None:
            inverse = {
                "type": "displacements",
                "path": groups[1],
                "interpolation": "linear",
                "name": "placed atlas to section",
            }
            warp = {"type": "bijection", "forward": forward, "inverse": inverse}
        ends = {"input": {"name": SECTION}, "output": {"name": PLACED}}
        deformation = [{**warp, "name": "the deformation", **ends}]
    atlas = record.atlas
    resolution = [float(v) for v in atlas["resolution_um"]]
    placement = {
        "type": "sequence",
        "name": "the linear placement",
        "input": {"name": PLACED},
        "output": {"name": ATLAS},
        "transformations": [
            {
                "type": "scale",
                "scale": [1.0 / mm, 1.0 / mm],
                "name": "millimetres to placed-atlas pixels",
            },
            {
                "type": "affine",
                "affine": _yx(record.placement.pixels_to_plane(mm)),
                "name": "placed-atlas pixels to native atlas-plane pixels",
            },
            {
                "type": "affine",
                "affine": _to_volume_yx(atlas["native_to_volume_index"]),
                "name": "native atlas-plane pixels to atlas volume indices",
            },
            {"type": "scale", "scale": resolution, "name": "volume indices to micrometres"},
        ],
    }
    links = [
        {"type": "identity", "input": {"name": SECTION, "path": group}, "output": {"name": SECTION}}
        for group in images
    ]
    return {
        "ome": {
            "version": OME_VERSION,
            "scene": {
                "coordinateSystems": [
                    _system(SECTION, _plane_axes("millimeter")),
                    _system(PLACED, _plane_axes("millimeter")),
                    _system(ATLAS, _atlas_axes(str(atlas.get("orientation", "")))),
                ],
                "coordinateTransformations": [*deformation, placement, *links],
            },
        }
    }


def _whole_map_groups(
    record: DeformableRecord,
) -> tuple[str, str | None] | None:
    step = record.stored_step
    if step is None:
        if record.inverse_field_mm is None:
            return FIELD_GROUP, None
        return FIELD_GROUP, INVERSE_GROUP
    if isinstance(step, EngineStep) and record.parent is None:
        return STEP_GROUP, STEP_INVERSE_GROUP
    return None


def _blosc(dtype: np.dtype[Any]) -> Any:
    from zarr.codecs import BloscCodec

    shuffle = "bitshuffle" if dtype.itemsize == 1 else "shuffle"
    return BloscCodec(cname="zstd", clevel=BLOSC_LEVEL, shuffle=shuffle)


def _array(group: Any, name: str, data: np.ndarray, dimensions: tuple[str, ...]) -> None:
    data = np.ascontiguousarray(data)
    group.create_array(
        name,
        data=data,
        chunks=data.shape,
        compressors=_blosc(data.dtype),
        dimension_names=dimensions,
    )


def _field_planes(field_mm: np.ndarray) -> np.ndarray:
    """``(rows, cols, 2)`` ``(dx, dy)`` as the stored ``(2, rows, cols)`` ``(dy, dx)``."""
    return np.stack([field_mm[..., 1], field_mm[..., 0]])


def write(directory: str | Path, record: DeformableRecord) -> Path:
    """Write *record*'s arrays as ``<directory>/warp.ome.zarr`` (replacing it); return its path."""
    import zarr

    path = Path(directory) / WARP_STORE
    if path.exists():
        remove_tree(path)
    mm = float(record.mm_per_px)
    root = zarr.open_group(str(path), mode="w", zarr_format=3)
    transforms = root.create_group("coordinateTransformations")

    step = record.stored_step
    whole = [("field", record.field_mm, SECTION)] if step is None else []
    if record.inverse_field_mm is not None and step is None:
        whole.append(("inverse_field", record.inverse_field_mm, PLACED))
    for name, field_mm, frame in whole:
        attributes = _field_attributes(name, frame, mm)
        group = transforms.create_group(name, attributes=attributes)
        planes = _field_planes(field_mm).astype(FIELD_DTYPE)
        _array(group, LEVEL, planes, ("c", "y", "x"))

    if isinstance(step, EngineStep):
        engine_fields = [
            ("step_field", step.field_mm, SECTION),
            ("step_inverse_field", step.inverse_field_mm, PLACED),
        ]
        for name, field_mm, frame in engine_fields:
            attributes = _field_attributes(name, frame, mm, step=step)
            group = transforms.create_group(name, attributes=attributes)
            planes = _field_planes(field_mm).astype(STEP_DTYPE)
            _array(group, LEVEL, planes, ("c", "y", "x"))

    images: list[str] = []
    for attribute, name in IMAGE_GROUPS.items():
        data = getattr(record, attribute)
        if data is None:
            continue
        group = root.create_group(
            name,
            attributes=_image_attributes(
                name, _system(SECTION, _plane_axes("millimeter")), [mm, mm]
            ),
        )
        _array(group, LEVEL, np.asarray(data), ("y", "x"))
        images.append(name)
    root.attrs.put(scene_attributes(record, images))
    return path


def _field_from_planes(planes: np.ndarray) -> np.ndarray:
    """Stored ``(2, rows, cols)`` ``(dy, dx)`` as float32 ``(rows, cols, 2)`` ``(dx, dy)``."""
    out = np.empty((planes.shape[1], planes.shape[2], 2), dtype=np.float32)
    out[..., 0] = planes[1]
    out[..., 1] = planes[0]
    return out


def _field(root: Any, group: str) -> np.ndarray:
    return _field_from_planes(np.asarray(root[f"{group}/{LEVEL}"][...]))


def _fast_array(array_dir: Path, *, copy: bool = True) -> np.ndarray | None:
    """Read a single-chunk little-endian Blosc Zarr v3 array directly without Zarr's event loop.

    Returns the array, or None when *array_dir* cannot be read by the direct path (caller falls
    back to ``zarr``).
    """
    import imagecodecs

    meta_file = array_dir / "zarr.json"
    if not meta_file.is_file():
        return None
    try:
        meta = json.loads(meta_file.read_bytes())
    except (OSError, ValueError):
        return None
    if meta.get("zarr_format") != 3 or meta.get("node_type") != "array":
        return None
    if meta.get("storage_transformers"):
        return None
    shape = meta.get("shape")
    grid = meta.get("chunk_grid") or {}
    if grid.get("name") != "regular":
        return None
    chunk_shape = (grid.get("configuration") or {}).get("chunk_shape")
    if not isinstance(shape, list) or shape != chunk_shape:
        return None
    encoding = meta.get("chunk_key_encoding") or {}
    if encoding.get("name") != "default":
        return None
    separator = (encoding.get("configuration") or {}).get("separator", "/")
    codecs = meta.get("codecs") or []
    if len(codecs) != 2 or codecs[0].get("name") != "bytes" or codecs[1].get("name") != "blosc":
        return None
    endian = (codecs[0].get("configuration") or {}).get("endian")
    if endian is not None and endian != sys.byteorder:
        return None
    try:
        dtype = np.dtype(meta["data_type"])
    except (KeyError, TypeError, ValueError):
        return None
    dims = tuple(int(n) for n in shape)
    chunk_key = "c" if not dims else separator.join(["c", *("0" for _ in dims)])
    chunk_file = array_dir / chunk_key
    if not chunk_file.is_file():
        return np.full(dims, meta.get("fill_value", 0), dtype=dtype)
    try:
        decoded = imagecodecs.blosc_decode(chunk_file.read_bytes(), numthreads=1)
        view = np.frombuffer(decoded, dtype=dtype).reshape(dims)
    except (OSError, ValueError):
        return None
    return view.copy() if copy else view


def _read_direct(path: Path) -> dict[str, np.ndarray | None] | None:
    """Read every stored array of *path* directly; None if any existing array needs ``zarr``."""
    arrays: dict[str, np.ndarray | None] = {}
    for key, group in FIELD_GROUPS.items():
        array_dir = path / group / LEVEL
        if not (array_dir / "zarr.json").is_file():
            arrays[key] = None
            continue
        planes = _fast_array(array_dir, copy=False)
        if planes is None:
            return None
        arrays[key] = _field_from_planes(planes)
    for attribute, name in IMAGE_GROUPS.items():
        array_dir = path / name / LEVEL
        if not (array_dir / "zarr.json").is_file():
            arrays[attribute] = None
            continue
        found = _fast_array(array_dir, copy=True)
        if found is None:
            return None
        arrays[attribute] = found
    return arrays


def read(directory: str | Path) -> dict[str, np.ndarray | None]:
    """The arrays of ``<directory>/warp.ome.zarr``, each None when not stored.

    They are the :data:`FIELD_GROUPS` fields as float32 ``(rows, cols, 2)``,
    then ``labels``, ``footprint``, ``left_out`` and ``weights``.
    ``FileNotFoundError`` without the store.
    """
    path = Path(directory) / WARP_STORE
    if not (path / "zarr.json").exists():
        raise FileNotFoundError(f"{path} does not exist")
    direct = _read_direct(path)
    if direct is not None:
        return direct
    import zarr

    root: Any = zarr.open_group(str(path), mode="r")
    members = {name for name, _ in root.members(max_depth=None)}
    arrays: dict[str, np.ndarray | None] = {}
    for key, group in FIELD_GROUPS.items():
        arrays[key] = _field(root, group) if f"{group}/{LEVEL}" in members else None
    for attribute, name in IMAGE_GROUPS.items():
        key = f"{name}/{LEVEL}"
        arrays[attribute] = np.asarray(root[key][...]) if key in members else None
    return arrays
