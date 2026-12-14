"""What the layers a script leaves are kept as in the job folder.

A layer's file goes under ``layers/`` (:attr:`JobLayout.layers_dir`). The
manifest ``layers/layers.json`` lists every layer ever made, with the call that
made it; which layers a section shows now is its ``layers`` in the state, so
undoing the call that made a layer hides it and redoing shows it again. The
files stay on disk.

``exports/layers/`` holds a copy of the layers a section shows at the last
``export_maps`` (:func:`export_layers`), with the manifest.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langslice.core.pictures.section_layers import Layer, save_layer
from langslice.core.stack.images import LayerRef
from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack
from langslice.job.folder.layout import JobLayout
from langslice.runtime.files import write_json_atomic

MANIFEST_FILE = "layers.json"
EXPORT_SUBDIR = "layers"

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
    record: Section,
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


def layer_rows(state: Stack) -> list[dict[str, Any]]:
    """Every layer the sections show, one row each (``section``, then the
    reference's fields), in stack order."""
    return [
        {"section": section.id, **ref.to_json()}
        for section in state.in_order()
        for ref in section.layers
    ]


def export_layers(layout: JobLayout, state: Stack) -> list[str]:
    """Copy the layers the sections show to ``exports/layers/`` with a
    manifest; the paths written (relative to the job folder). Nothing when no
    section has a layer."""
    rows = layer_rows(state)
    if not rows:
        return []
    target = layout.exports_dir / EXPORT_SUBDIR
    target.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    listed = []
    for row in rows:
        source = layout.resolve(row["file"])
        if not source.is_file():
            continue
        destination = target / source.name
        shutil.copy2(source, destination)
        written.append(layout.relative(destination))
        listed.append({**row, "file": source.name})
    write_json_atomic(str(target / MANIFEST_FILE), {"layers": listed})
    written.append(layout.relative(target / MANIFEST_FILE))
    return written
