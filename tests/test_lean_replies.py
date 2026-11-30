"""The MCP door sends an agent the tool's answer without its provenance."""

from __future__ import annotations

import json
from pathlib import Path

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
    lean = lean_reply(FIT)
    row = lean["results"][0]
    assert row == {
        "id": "a__s01.png",
        "status": "ok",
        "displacement_mm": {"max": 0.5, "median": 0.1},
        "transform": {"rotation_deg": 1.0},
    }
    assert lean["settings"] == FIT["settings"]
    assert lean["pictures"] == FIT["pictures"]
    assert lean["interval_breaks"] == []
    assert "order" not in lean and "changed" not in lean


def test_lean_reply_leaves_a_non_mapping_alone() -> None:
    assert lean_reply([1, None]) == [1, None]


def test_full_reply_is_saved_in_order(tmp_path: Path) -> None:
    first = save_full_reply(tmp_path, "elastix_affine", FIT)
    second = save_full_reply(tmp_path, "look", {"status": "ok"})
    assert first.name == "00001_elastix_affine.json"
    assert second.name == "00002_look.json"
    assert json.loads(first.read_text(encoding="utf-8")) == FIT
