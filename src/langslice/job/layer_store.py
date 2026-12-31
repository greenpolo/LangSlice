"""What the layers a script leaves are kept as in the job folder."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langslice.core.pictures.section_layers import Layer, save_layer
from langslice.core.stack.images import LayerRef
from langslice.core.stack.section import SectionRecord
from langslice.job.folder.layout import JobLayout
from langslice.runtime.files import write_json_atomic

MANIFEST_FILE = "layers.json"

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def manifest_path(layout: JobLayout) -> Path:
    return layout.layers_dir / MANIFEST_FILE


def read_manifest(layout: JobLayout, maker: str) -> dict[str, Any]:
    """The manifest (``tool``, ``next``, ``layers``); empty when there is none."""
    try:
        held = json.loads(manifest_path(layout).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"tool": maker, "next": 1, "layers": []}
    return held if isinstance(held, dict) else {"tool": maker, "next": 1, "layers": []}


def register_layer(
    layout: JobLayout,
    record: SectionRecord,
    maker: str,
    call: str,
    layer: Layer,
    *,
    persist: bool = True,
) -> dict[str, Any]:
    """Write *layer*'s file under ``layers/``, list it in the manifest and
    return its reference (what the section's ``layers`` holds). A layer of the
    same name on the section replaces the earlier one's reference (the earlier
    file stays). *persist* False writes nothing (a dry run) and returns the
    reference the layer would have."""
    manifest = read_manifest(layout, maker)
    number = int(manifest.get("next", 1))
    name = layer.name or maker
    stem = (
        layout.layers_dir
        / f"{layout.section_name(record.id)}_{number:04d}_{_UNSAFE.sub('_', name)}"
    )
    suffix = {
        "points": ".csv",
        "lines": ".json",
        "labels": ".png",
        "scalar": ".npz",
        "picture": ".png",
    }[layer.kind]
    if persist:
        written = save_layer(layer, stem)
        suffix = written.suffix
    ref = {
        "id": f"{maker}/{number}",
        "name": name,
        "kind": layer.kind,
        "frame": layer.frame,
        "file": layout.relative(stem.with_suffix(suffix)),
        "tool": maker,
        "call": call,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    if persist:
        manifest["tool"] = maker
        manifest["next"] = number + 1
        manifest.setdefault("layers", []).append({**ref, "section": record.id})
        layout.layers_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(str(manifest_path(layout)), manifest)
    kept = [item for item in record.layers if item.name != name]
    record.layers = [*kept, LayerRef.from_json(ref)]
    return ref
