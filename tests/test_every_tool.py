"""Every tool of a job runs once on the small synthetic brain.

One job with every task on is taken through the tools in the order a
registration uses them. Each call is checked for its status alone (``ok``, or
the refusal code a wrong argument must give), the undo steps for restoring the
state they took back, and the finished job for its files. It pins no pixel and
no wording: it is the net under a change that removes or moves code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import langslice
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS

SECTIONS = list(POSITIONS)
FIRST = SECTIONS[0]
OK = "ok"
ENGINE_TOOLS = {
    "stalign_lddmm",
    "stalign_plane_search",
    "spomialign",
    "emlddmm_stack",
    "emlddmm_plane",
}
NEEDS_DOWNLOADED_WEIGHTS = {"spomialign"}
Call = tuple[str, dict[str, Any], str]


def placed() -> list[dict[str, Any]]:
    return [{"id": name, "position_mm": position} for name, position in POSITIONS.items()]


def moved() -> list[dict[str, Any]]:
    return [
        {"id": SECTIONS[0], "rotation_deg": 3.0, "translate_x_mm": 0.02, "scale_x": 1.02},
        {"id": SECTIONS[1], "rotation_deg": -2.0},
        {"id": SECTIONS[2], "translate_y_mm": 0.01},
    ]


def pairs(picture: int) -> list[dict[str, Any]]:
    ends = [
        ((100.0, 100.0), (104.0, 102.0)),
        ((200.0, 120.0), (198.0, 123.0)),
        ((150.0, 200.0), (152.0, 204.0)),
    ]
    return [
        {
            "atlas": {"picture": picture, "x": atlas[0], "y": atlas[1]},
            "section": {"picture": picture, "x": section[0], "y": section[1]},
        }
        for atlas, section in ends
    ]


def before_fits() -> list[Call]:
    absent = [{"id": "absent.png", "position_mm": 0.1}]
    return [
        ("status", {}, OK),
        ("look", {"mode": "section", "sections": SECTIONS}, OK),
        ("look", {"mode": "atlas", "positions_mm": [0.1, 0.15, 0.2]}, OK),
        ("look", {"mode": "atlas", "positions_mm": [0.15], "atlas_layers": ["borders"]}, OK),
        ("position_sections", {"sections": placed()}, OK),
        (
            "position_sections",
            {"cutting_angles": {"pitch_deg": 1.0, "yaw_deg": -0.5}, "view": False},
            OK,
        ),
        ("position_sections", {"sections": absent}, "NOT_FOUND"),
        ("position_sections", {"sections": [{"id": FIRST, "pos": 0.1}]}, "BAD_ARGUMENT"),
        ("look", {"mode": "positioning", "sections": SECTIONS}, OK),
        ("look", {"mode": "overlay", "sections": SECTIONS, "sheet": True}, OK),
        ("look", {"mode": "overlay", "sections": [FIRST]}, OK),
        ("zoom", {"box": [30.0, 30.0, 110.0, 90.0]}, OK),
        ("zoom", {"region": "root"}, OK),
        ("grep_atlas", {"query": "root"}, OK),
        ("grep_atlas_view", {"regions": ["root"], "positions_mm": [0.15]}, OK),
        ("make_image", {"name": "inv", "invert": True, "clahe_clip": 2.0}, OK),
        ("make_image", {"name": "soft", "gamma": 0.5, "sections": [FIRST], "view": False}, OK),
        ("make_image", {"name": "soft", "delete": True}, OK),
        ("interactive_transform", {"sections": moved()}, OK),
        ("mark_damage", {"section": FIRST, "regions": ["root"], "note": "tear"}, OK),
        ("mark_damage", {"section": FIRST, "regions": []}, OK),
    ]


def fits() -> list[Call]:
    return [
        ("elastix_affine", {"sections": SECTIONS}, OK),
        ("elastix_affine", {"sections": [FIRST], "section_image": "inv", "view": False}, OK),
        ("elastix_affine", {"sections": [FIRST], "restrict_to": ["root"], "view": False}, OK),
        ("restore_registration", {"sections": [{"id": FIRST, "registration": 1}]}, OK),
        ("restore_registration", {"sections": [{"id": FIRST, "registration": 99}]}, "NOT_FOUND"),
        ("make_mask", {"name": "tissue", "sections": [FIRST]}, OK),
        ("elastix_affine", {"sections": [FIRST], "mask": "tissue", "view": False}, OK),
        ("look", {"mode": "section", "sections": [FIRST], "masks": ["tissue"]}, OK),
        ("make_mask", {"name": "tissue", "delete": True}, OK),
        ("fireants_syn", {"sections": SECTIONS[:2]}, OK),
        ("fireants_syn", {"sections": SECTIONS[2:], "detail": "coarse", "view": False}, OK),
        ("look", {"mode": "overlay", "sections": [FIRST], "warp": "none"}, OK),
        ("look", {"mode": "overlay", "sections": [FIRST], "registrations": {FIRST: 1}}, OK),
        ("stalign_plane_search", {"sections": [FIRST], "view": False}, OK),
        ("stalign_lddmm", {"sections": [FIRST], "iterations": 30, "view": False}, OK),
        ("emlddmm_plane", {"sections": SECTIONS, "slot_um": 50.0, "iterations": 5}, OK),
        ("wait", {}, OK),
        ("emlddmm_stack", {"sections": SECTIONS, "slot_um": 50.0, "iterations": 5}, OK),
    ]


def after_fits() -> list[Call]:
    return [
        ("note", {"text": "a note"}, OK),
        ("list_files", {}, OK),
        ("search_files", {"query": "position_mm", "path": "state.json"}, OK),
        ("read_file", {"path": "job.json", "limit": 20}, OK),
        ("read_file", {"path": "../s0.png"}, "BAD_ARGUMENT"),
        ("review_comments", {}, OK),
        ("export_maps", {"sections": [FIRST]}, OK),
        ("status", {}, OK),
        ("submit", {"summary": "Every tool.", "notes": [], "interval_breaks": []}, OK),
    ]


def outcome(reply: dict[str, Any]) -> str:
    return OK if reply["status"] == OK else str(reply["error"])


def run(job: Any, calls: list[Call], called: set[str]) -> None:
    for tool, arguments, expected in calls:
        reply = getattr(job, tool)(**arguments)
        assert outcome(reply) == expected, (tool, arguments, reply)
        called.add(tool)


def saved_sections(job: Any) -> Any:
    return json.loads(Path(job.folder, "state.json").read_text(encoding="utf-8"))["slices"]


def test_every_tool_runs_on_the_synthetic_brain(images: Path) -> None:
    called: set[str] = set()
    flipped: list[Call] = [
        ("interactive_transform", {"sections": [{"id": FIRST, "flip": True}]}, OK)
    ]
    with langslice.create_job(
        images,
        pixel_size_um=PIXEL_SIZE_UM,
        preprocess="none",
        tasks=["position", "transform", "nonlinear"],
    ) as job:
        run(job, before_fits(), called)
        held = saved_sections(job)
        run(job, flipped, called)
        changed = saved_sections(job)
        assert changed != held
        run(job, [("undo", {}, OK)], called)
        assert saved_sections(job) == held
        run(job, [("redo", {}, OK)], called)
        assert saved_sections(job) == changed
        run(job, [("undo", {}, OK)], called)
        run(job, fits(), called)
        assert job.wait()["status"] == OK
        picture = job.look(mode="overlay", sections=[FIRST])["pictures"][0]["id"]
        landmarks: list[Call] = [
            ("set_landmarks", {"section": FIRST, "pairs": pairs(picture)}, OK),
            ("landmark_triangulation", {"section": FIRST}, OK),
            ("set_landmarks", {"section": FIRST, "delete": ["L1"], "view": False}, OK),
        ]
        run(job, landmarks, called)
        run(job, after_fits(), called)
        offered = set(job.verbs)
        folder = Path(job.folder)
    assert offered - called == NEEDS_DOWNLOADED_WEIGHTS, sorted(offered ^ called)
    assert ENGINE_TOOLS <= offered
    registration = json.loads((folder / "registration.json").read_text(encoding="utf-8"))
    assert len(registration["sections"]) == len(POSITIONS)
    assert list((folder / "sections").glob("*/maps.json"))
