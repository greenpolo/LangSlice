"""The MCP door sends an agent the tool's answer without its provenance."""

from __future__ import annotations

import json
from pathlib import Path

from langslice.core.stack.section import Section
from langslice.core.stack.stack import Stack
from langslice.doors.tools.lean import lean_reply, save_full_reply

FIT = {
    "status": "ok",
    "settings": {"section_image": "preprocessed", "atlas_image": "nissl", "mask": "none"},
    "results": [
        {
            "id": "a__s01.png",
            "status": "ok",
            "settings": {"section_image": "preprocessed", "mask": "none"},
            "inputs": {"section_image": {"file": "sections/a/images/p.png", "digest": "abc"}},
            "engine_settings": {"iterations": [100, 70]},
            "calibration": {"section_um_per_px": 31.7},
            "runtime_s": 2.5,
            "estimated": None,
            "flags": [],
            "displacement_mm": {"max": 0.5, "median": 0.1},
            "transform": {"rotation_deg": 1.0, "pivot": [0.5, 0.5]},
        }
    ],
    "order": ["a__s01.png", "a__s02.png"],
    "changed": [{"id": "a__s01.png", "damage_note": "long", "position_mm": 4.8}],
    "interval_breaks": [],
    "pictures": [{"id": 7, "caption": "a__s01.png overlay"}],
}


def test_lean_reply_keeps_what_the_agent_acts_on() -> None:
    lean = lean_reply(FIT, tool="fireants_syn", names={"a__s01.png": "s01"})
    row = lean["results"][0]
    assert row == {
        "id": "s01",
        "status": "ok",
        "displacement_mm": "median 0.10, max 0.50 mm",
    }
    assert lean["settings"] == FIT["settings"]
    assert lean["pictures"] == [{"id": 7}]
    assert lean["interval_breaks"] == []
    assert "order" not in lean and "changed" not in lean


def test_transform_is_one_line_and_defaults_go() -> None:
    transform = {
        "kind": "elastix",
        "rotation_deg": -1.622,
        "scale_x": 1.0324,
        "scale_y": 1.1142,
        "translate_x_mm": -0.2604,
        "translate_y_mm": -3.4251,
        "shear": -0.0557,
        "mirrored": False,
    }
    lean = lean_reply(
        {"rows": [{"id": "s01", "flip": False, "damaged": False, "transform": transform}]}
    )
    assert lean["rows"] == [
        {
            "id": "s01",
            "transform": "elastix: rot -1.6, scale 1.032/1.114, shift -0.26/-3.43 mm, shear -0.056",
        }
    ]


def test_transform_of_a_drawn_section_is_left_to_its_picture() -> None:
    transform = {
        "rotation_deg": 1.0,
        "scale_x": 1.0,
        "scale_y": 1.0,
        "translate_x_mm": 0.0,
        "translate_y_mm": 0.0,
    }
    body = {
        "results": [{"id": "a__s01.png", "transform": transform, "position_mm": 7.0}],
        "pictures": [{"id": 3, "caption": "a__s01.png overlay, at 7.00 mm; rot 1.0"}],
    }
    lean = lean_reply(body, names={"a__s01.png": "s01"})
    assert lean["results"] == [{"id": "s01", "position_mm": 7.0}]


def test_submit_reply_leaves_out_the_status_table() -> None:
    lean = lean_reply({"status": "ok", "rows": [{"id": "a"}], "interval_breaks": []}, tool="submit")
    assert lean == {"status": "ok", "interval_breaks": []}


def test_short_names_drop_the_shared_start_and_resolve() -> None:
    ids = ["hbp-00173_262_902_1322__s01.png", "hbp-00173_262_902_1322__s28.png"]
    stack = Stack.model_construct(slices=[Section.model_construct(id=i) for i in ids])
    assert stack.short_names() == {ids[0]: "s01", ids[1]: "s28"}
    found = stack.resolve("s28")
    assert found is not None and found.id == ids[1]


def test_short_names_keep_stems_when_they_would_clash() -> None:
    ids = ["brain_1.png", "brain_1.tif"]
    stack = Stack.model_construct(slices=[Section.model_construct(id=i) for i in ids])
    assert stack.short_names() == {ids[0]: "brain_1", ids[1]: "brain_1"}


def test_lean_reply_leaves_a_non_mapping_alone() -> None:
    assert lean_reply([1, None]) == [1, None]


def test_full_reply_is_saved_in_order(tmp_path: Path) -> None:
    first = save_full_reply(tmp_path, "elastix_affine", FIT)
    second = save_full_reply(tmp_path, "look", {"status": "ok"})
    assert first.name == "00001_elastix_affine.json"
    assert second.name == "00002_look.json"
    assert json.loads(first.read_text(encoding="utf-8")) == FIT
