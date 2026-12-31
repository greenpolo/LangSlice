"""The MCP door sends an agent what it acts on and keeps the whole answer in the job folder."""

from __future__ import annotations

import json
from pathlib import Path

from langslice.core.stack.section import SectionRecord
from langslice.core.stack.stack import Stack
from langslice.core.stack.status import StatusRow
from langslice.job.folder.layout import JobLayout
from langslice.mcp.pages import save_reply
from langslice.mcp.server import agent_row


def test_status_names_transform_and_warp_by_kind_and_leaves_defaults_out() -> None:
    row = StatusRow(
        id="a__s28.png",
        position_mm=10.21,
        position_source="written",
        delta_to_next_mm=0.2,
        flip=False,
        rotation_deg=0.0,
        cutting_angles_deg=None,
        damaged=True,
        damaged_regions=["Brain:left"],
        damage_note="",
        damage_by_user=False,
        transform={"kind": "elastix", "rotation_deg": 4.8, "scale_x": 1.06},
        deformation={
            "method": "fireants_syn",
            "steps": ["fireants_syn"],
            "settings": {"smoothness_um": 60.0},
        },
        landmarks=None,
    )
    assert agent_row(row) == {
        "id": "a__s28.png",
        "position_mm": 10.21,
        "delta_to_next_mm": 0.2,
        "damaged_regions": ["Brain:left"],
        "transform": "elastix",
        "deformation": "fireants_syn",
    }


def test_short_names_drop_the_shared_start_and_resolve() -> None:
    ids = ["hbp-00173_262_902_1322__s01.png", "hbp-00173_262_902_1322__s28.png"]
    stack = Stack.model_construct(slices=[SectionRecord.model_construct(id=i) for i in ids])
    assert stack.short_names() == {ids[0]: "s01", ids[1]: "s28"}
    found = stack.resolve("s28")
    assert found is not None and found.id == ids[1]


def test_short_names_keep_stems_when_they_would_clash() -> None:
    ids = ["brain_1.png", "brain_1.tif"]
    stack = Stack.model_construct(slices=[SectionRecord.model_construct(id=i) for i in ids])
    assert stack.short_names() == {ids[0]: "brain_1", ids[1]: "brain_1"}


def test_full_reply_is_saved_in_order(tmp_path: Path) -> None:
    layout = JobLayout(tmp_path)
    full = {"rows": [{"id": "a__s01.png", "position_mm": 4.8}]}
    save_reply(layout, "status", json.dumps(full))
    save_reply(layout, "look", json.dumps({"pictures": []}))
    saved = sorted((tmp_path / "logs" / "replies").iterdir())
    assert [path.name for path in saved] == ["000001_status.json", "000002_look.json"]
    assert json.loads(saved[0].read_text(encoding="utf-8")) == full
