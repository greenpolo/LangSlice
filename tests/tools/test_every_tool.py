"""Every tool of a job runs once on the small synthetic brain.

One job with every task on is taken through the tools in the order a
registration uses them. Each call is checked for its status (``ok``, or the
refusal code a wrong argument must give) and for the one effect it must have on
the job (the damage a section carries, the landmark pairs it holds, the image
made, the picture saved, the files written). The placements and fits between
the tools are a script's writes. It pins no pixel and no wording: it is the net
under a change that removes or moves code.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import langslice
from langslice.library.masks import AtlasMask
from tests.registration_calls import fireants
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS, fit_affine

pytestmark = pytest.mark.slow

SECTIONS = list(POSITIONS)
FIRST = SECTIONS[0]
OK = "ok"
Effect = Callable[[Any, dict[str, Any]], None]
Call = tuple[str, dict[str, Any], str, Effect]


def row(job: Any, name: str) -> dict[str, Any]:
    return next(entry for entry in job.status()["rows"] if entry["id"] == name)


def nothing(job: Any, reply: dict[str, Any]) -> None:
    return None


def sections_listed(job: Any, reply: dict[str, Any]) -> None:
    assert [entry["id"] for entry in reply["rows"]] == SECTIONS
    assert [entry["position_mm"] for entry in reply["rows"]] == list(POSITIONS.values())


def pictures_saved(job: Any, reply: dict[str, Any]) -> None:
    assert reply["pictures"]
    for shown in reply["pictures"]:
        assert job.pictures.saved(shown["id"]).path.is_file()


def image_made(job: Any, reply: dict[str, Any]) -> None:
    assert "inv" in reply["section_images"]
    assert all("inv" in job.section(name).image_names for name in SECTIONS)


def image_made_for_one(job: Any, reply: dict[str, Any]) -> None:
    assert "soft" in job.section(FIRST).image_names
    assert "soft" not in job.section(SECTIONS[1]).image_names


def image_deleted(job: Any, reply: dict[str, Any]) -> None:
    assert all("soft" not in job.section(name).image_names for name in SECTIONS)


def damage_is(regions: tuple[str, ...]) -> Effect:
    def check(job: Any, reply: dict[str, Any]) -> None:
        assert tuple(job.section(FIRST).damaged_regions) == regions
        assert row(job, FIRST)["damaged"] is bool(regions)
        assert all(not job.section(name).damaged_regions for name in SECTIONS[1:])

    return check


def landmarks_are(*ids: str) -> Effect:
    def check(job: Any, reply: dict[str, Any]) -> None:
        assert [pair["id"] for pair in reply["landmarks"]] == list(ids)
        assert row(job, FIRST)["landmarks"]["total"] == len(ids)

    return check


def triangulated(job: Any, reply: dict[str, Any]) -> None:
    assert row(job, FIRST)["deformation"]["method"] == "landmark_triangulation"
    assert row(job, FIRST)["landmarks"]["warp"] == "matches the pairs"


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
        ("status", {}, OK, sections_listed),
        ("machine", {}, OK, nothing),
        ("look", {"mode": "section", "sections": SECTIONS}, OK, pictures_saved),
        ("look", {"mode": "atlas", "positions_mm": [0.1, 0.15, 0.2]}, OK, pictures_saved),
        (
            "look",
            {"mode": "atlas", "positions_mm": [0.15], "atlas_layers": ["borders"]},
            OK,
            pictures_saved,
        ),
        ("look", {"mode": "positioning", "sections": SECTIONS}, OK, pictures_saved),
        ("look", {"mode": "overlay", "sections": SECTIONS, "sheet": True}, OK, pictures_saved),
        ("look", {"mode": "overlay", "sections": [FIRST]}, OK, pictures_saved),
        ("zoom", {"box": [30.0, 30.0, 110.0, 90.0]}, OK, pictures_saved),
        ("zoom", {"region": "root"}, OK, pictures_saved),
        ("make_image", {"name": "inv", "invert": True, "clahe_clip": 2.0}, OK, image_made),
        (
            "make_image",
            {"name": "soft", "gamma": 0.5, "sections": [FIRST], "view": False},
            OK,
            image_made_for_one,
        ),
        ("make_image", {"name": "soft", "delete": True}, OK, image_deleted),
        (
            "mark_damage",
            {"section": FIRST, "regions": ["root"], "note": "tear"},
            OK,
            damage_is(("root",)),
        ),
        ("mark_damage", {"section": FIRST, "regions": []}, OK, damage_is(())),
    ]


def files_written(job: Any, reply: dict[str, Any]) -> None:
    assert reply["written"] == [FIRST]
    folder = Path(job.folder) / "sections" / FIRST.removesuffix(".png")
    assert (folder / "maps.json").is_file()
    assert all(Path(entry["path"]).is_file() for entry in reply["files"])


def overlay_without_warp(job: Any, reply: dict[str, Any]) -> None:
    assert "deformation drawn" not in reply["pictures"][0]["caption"]
    assert job.pictures.saved(reply["pictures"][0]["id"]).path.is_file()


def overlay_of_registration(job: Any, reply: dict[str, Any]) -> None:
    assert reply["pictures"] and job.pictures.saved(reply["pictures"][0]["id"]).path.is_file()


def no_comments(job: Any, reply: dict[str, Any]) -> None:
    assert reply["comments"] == [] and reply["open"] == 0


def after_fits() -> list[Call]:
    return [
        (
            "look",
            {"mode": "overlay", "sections": [FIRST], "warp": "none"},
            OK,
            overlay_without_warp,
        ),
        (
            "look",
            {"mode": "overlay", "sections": [FIRST], "registrations": {FIRST: 1}},
            OK,
            overlay_of_registration,
        ),
        ("review_comments", {}, OK, no_comments),
        ("export_maps", {"sections": [FIRST]}, OK, files_written),
        ("status", {}, OK, sections_listed),
        ("submit", {"summary": "Every tool.", "notes": [], "interval_breaks": []}, OK, nothing),
    ]


def outcome(reply: dict[str, Any]) -> str:
    return OK if reply["status"] == OK else str(reply["error"])


def run(job: Any, calls: list[Call], called: set[str]) -> None:
    for tool, arguments, expected, effect in calls:
        reply = getattr(job, tool)(**arguments)
        assert outcome(reply) == expected, (tool, arguments, reply)
        effect(job, reply)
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
        assert [job.section(name).position_mm for name in SECTIONS] == list(POSITIONS.values())
        assert job.status()["cutting_angles_deg"] == {"pitch": 1.0, "yaw": -0.5}
        run(job, looking(), called)
        fit_affine(job, SECTIONS)
        assert all(job.section(name).affine is not None for name in SECTIONS)
        fit_affine(job, [FIRST], fixed="inv")
        fit_affine(job, [FIRST], moving_mask=AtlasMask.from_regions(job.atlas.regions(["root"])))
        warped = job.write(fireants([job.section(name) for name in SECTIONS]))
        assert warped.ok, warped
        assert all(job.section(name).deformation is not None for name in SECTIONS)
        picture = job.look(mode="overlay", sections=[FIRST])["pictures"][0]["id"]
        landmarks: list[Call] = [
            (
                "set_landmarks",
                {"section": FIRST, "pairs": pairs(picture)},
                OK,
                landmarks_are("L1", "L2", "L3"),
            ),
            ("landmark_triangulation", {"section": FIRST}, OK, triangulated),
            (
                "set_landmarks",
                {"section": FIRST, "delete": ["L1"], "view": False},
                OK,
                landmarks_are("L2", "L3"),
            ),
        ]
        run(job, landmarks, called)
        run(job, after_fits(), called)
        offered = set(job.verbs)
        folder = Path(job.folder)
    assert offered == called, sorted(offered ^ called)
    registration = json.loads((folder / "registration.json").read_text(encoding="utf-8"))
    assert len(registration["sections"]) == len(POSITIONS)
    assert list((folder / "sections").glob("*/maps.json"))
