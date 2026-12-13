"""Every tool of a job runs once on the small synthetic brain.

One job with every task on is taken through the tools in the order a
registration uses them. Each call is checked for its status alone (``ok``, or
the refusal code a wrong argument must give), and the finished job for its
files. The placements and fits between the tools are a script's writes. It pins no pixel and
no wording: it is the net under a change that removes or moves code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import langslice
from langslice.engines import fireants
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS, fit_affine

SECTIONS = list(POSITIONS)
FIRST = SECTIONS[0]
OK = "ok"
Call = tuple[str, dict[str, Any], str]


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


def looking() -> list[Call]:
    return [
        ("status", {}, OK),
        ("machine", {}, OK),
        ("look", {"mode": "section", "sections": SECTIONS}, OK),
        ("look", {"mode": "atlas", "positions_mm": [0.1, 0.15, 0.2]}, OK),
        ("look", {"mode": "atlas", "positions_mm": [0.15], "atlas_layers": ["borders"]}, OK),
        ("look", {"mode": "positioning", "sections": SECTIONS}, OK),
        ("look", {"mode": "overlay", "sections": SECTIONS, "sheet": True}, OK),
        ("look", {"mode": "overlay", "sections": [FIRST]}, OK),
        ("zoom", {"box": [30.0, 30.0, 110.0, 90.0]}, OK),
        ("zoom", {"region": "root"}, OK),
        ("make_image", {"name": "inv", "invert": True, "clahe_clip": 2.0}, OK),
        ("make_image", {"name": "soft", "gamma": 0.5, "sections": [FIRST], "view": False}, OK),
        ("make_image", {"name": "soft", "delete": True}, OK),
        ("mark_damage", {"section": FIRST, "regions": ["root"], "note": "tear"}, OK),
        ("mark_damage", {"section": FIRST, "regions": []}, OK),
    ]


def after_fits() -> list[Call]:
    return [
        ("look", {"mode": "overlay", "sections": [FIRST], "warp": "none"}, OK),
        ("look", {"mode": "overlay", "sections": [FIRST], "registrations": {FIRST: 1}}, OK),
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


def test_every_tool_runs_on_the_synthetic_brain(images: Path) -> None:
    called: set[str] = set()
    with langslice.create_job(
        images,
        pixel_size_um=PIXEL_SIZE_UM,
        preprocess="none",
        tasks=["position", "transform", "nonlinear"],
    ) as job:
        placed = job.write(
            [job.section(name).placed_at(position) for name, position in POSITIONS.items()],
            angles=(1.0, -0.5),
        )
        assert placed.ok, placed
        run(job, looking(), called)
        fit_affine(job, SECTIONS)
        fit_affine(job, [FIRST], section_image="inv")
        fit_affine(job, [FIRST], restrict_to=["root"])
        warped = job.write(fireants([job.section(name) for name in SECTIONS], detail="coarse"))
        assert warped.ok, warped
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
    assert offered == called, sorted(offered ^ called)
    registration = json.loads((folder / "registration.json").read_text(encoding="utf-8"))
    assert len(registration["sections"]) == len(POSITIONS)
    assert list((folder / "sections").glob("*/maps.json"))
