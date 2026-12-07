"""The building blocks a script composes its own method from.

A script reaches the atlas (``job.atlas``) and a section (``job.section``),
puts the atlas on a section's grid at any candidate plane, reads a proposal
as a pixel map, and looks at candidates on one sheet. These tests hold that
the pieces agree with each other and with the job's own tools, and that a
script's pictures are saved as ``look`` saves its own.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from langslice.core.atlas.planes import AtlasPlanes
from langslice.core.atlas.regions import Regions
from langslice.core.pictures.sheet import MAX_TILES
from langslice.core.plugins import ToolError
from langslice.core.refusal import RefusalCode
from langslice.plugins.picture import Picture, array_tile
from langslice.plugins.pictures import NOT_WRITTEN
from tests.synthetic_job import POSITIONS, synthetic_job

SECTION = "s0.png"


def test_a_script_reaches_the_atlas_and_a_section_from_the_job() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        atlas, section = job.atlas, job.section("s0")
        assert section.id == SECTION and [held.id for held in job.sections] == list(POSITIONS)
        assert section.position_mm == POSITIONS[SECTION] and section.affine is None
        assert atlas.name and atlas.slicing == "coronal" and len(atlas.shape) == 3
        assert "template" in atlas.images and atlas.volume("annotation").shape == atlas.shape
        assert [row["acronym"] for row in atlas.find("ctx")] == ["CTX"]
        assert atlas.placement_of([1.0, 0.0, 0.0], [100.0, 0.0, 0.0])["position_mm"] == 0.1
        assert section.image_names and section.raster().array.ndim == 3
        assert np.array_equal(
            section.plane.sample("annotation"), atlas.planes(0.1).sample("annotation")
        )
        frame = section.frame()
        points = section.to_atlas_um([[10.0, 10.0]])
        assert points.shape == (1, 3)
        with pytest.raises(ToolError, match="grid is one of"):
            section.to_atlas_um([[10.0, 10.0]], grid="canvas")
        assert isinstance(frame.plane, AtlasPlanes) and frame.plane.batch_shape == ()
        assert float(frame.plane.position_mm) == frame.position_mm
        assert np.array_equal(frame.plane.sample("annotation"), frame.atlas["annotation"])
        assert np.array_equal(frame.plane.sample("template"), frame.atlas["template"])
        held = atlas.planes(sections=list(POSITIONS))
        assert held.batch_shape == (3,)
        assert np.allclose(held.position_mm, list(POSITIONS.values()))
        assert np.array_equal(held[0].sample("annotation"), frame.atlas["annotation"])
        depths = np.array([0.1, 0.15, 0.2])
        table = atlas.planes(depths[:, None], pitch_deg=np.array([0.0, 3.0])[None, :])
        regions = atlas.regions(["CTX", "CTX:left", "STR"])
        assert isinstance(regions, Regions)
        areas = table.areas_mm2(regions)
        assert areas.shape == (3, 2, 3) and (areas[..., 1] < areas[..., 0]).all()
        with pytest.raises(ToolError) as unknown:
            atlas.regions(["Nope"])
        assert unknown.value.code == RefusalCode.NOT_FOUND
        with pytest.raises(ToolError) as sided:
            atlas.regions(["CTX:port"])
        assert sided.value.code == RefusalCode.BAD_ARGUMENT
        for wrong in ({}, {"position_mm": 0.1, "sections": [SECTION]}, {"position_mm": np.nan}):
            with pytest.raises(ToolError) as refused:
                atlas.planes(**wrong)
            assert refused.value.code == RefusalCode.BAD_ARGUMENT


def test_the_atlas_lands_on_the_sections_grid_through_a_proposals_matrix() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
        section = job.section(SECTION)
        frame = section.frame()
        height, width = frame.image.shape[:2]
        stored = np.linalg.inv(frame.placed_atlas_to_section)
        here = frame.native_xy()
        assert here.shape == (height, width, 2)
        corner = stored @ np.array([width - 1.0, height - 1.0, 1.0])
        assert np.allclose(here[-1, -1], corner[:2])
        moved = stored[:2].copy()
        moved[0, 2] += 3.0
        proposal = section.transform_from(moved, note="shifted", digest=frame.digest)
        assert np.allclose(proposal.matrix, moved, atol=1e-6)
        assert np.allclose(frame.native_xy(proposal.matrix), here + [3.0, 0.0], atol=1e-6)
        assert np.allclose(proposal.map, here + [3.0, 0.0], atol=1e-6)
        turned = proposal.transform
        assert turned is not None and turned.params is not None and turned.note == "shifted"
        again = section.transform_from(params=turned.params, note="shifted")
        assert np.allclose(again.matrix, proposal.matrix) and again.transform == turned
        on_section = frame.plane.sample("annotation", xy=here)
        assert on_section.shape == (height, width)
        inside = frame.atlas["annotation"] > 0
        assert (
            abs(
                int((on_section > 0).sum())
                - int(inside.sum()) * abs(np.linalg.det(frame.placed_atlas_to_section[:2, :2]))
            )
            < 0.05 * (on_section > 0).sum()
        )
        candidate = POSITIONS[SECTION] + 0.05
        elsewhere = section.fit("elastix_affine", position_mm=candidate)
        assert elsewhere.matrix.shape == (2, 3) and np.isfinite(elsewhere.matrix).all()
        plane = job.atlas.planes(candidate)
        assert plane.sample("template", xy=frame.native_xy(elsewhere.matrix)).shape == (
            height,
            width,
        )
        with pytest.raises(ToolError, match="2x3"):
            frame.native_xy(np.eye(2))


def test_a_script_tiles_candidates_and_saves_what_it_shows() -> None:
    with synthetic_job(positions=POSITIONS) as job:
        assert job.elastix_affine(sections=[SECTION])["status"] == "ok"
        pictures = job.pictures
        before = job.status()["rows"]
        candidates = [POSITIONS[SECTION] + step for step in (0.0, 0.05)]
        section = job.section(SECTION)
        tiles = [section.placed_at(mm).picture() for mm in candidates]
        sheet = pictures.sheet(tiles, labels=[f"{mm:.2f} mm" for mm in candidates], title="depths")
        assert all(tile.number is None and tile.path is None for tile in tiles)
        assert sheet.image.width >= max(tile.image.width for tile in tiles) * 0.5
        saved = pictures.show(sheet)
        assert len(saved) == 1 and isinstance(saved[0], Picture)
        assert saved[0].path.is_file() and saved[0].number > 0
        assert NOT_WRITTEN in saved[0].caption and "0.15 mm" in saved[0].caption
        view = json.loads((saved[0].path.parent / "view.json").read_text(encoding="utf-8"))
        assert view["tool"] == "script" and view["sections"] == [SECTION]
        assert view["extra"] == {"registrations": {}}
        cropped = job.zoom(picture=saved[0].number, box=[10, 10, 120, 120])
        assert cropped["status"] == "ok", cropped

        alone = pictures.show(section.overlay(section.placed_at(0.12)))[0]
        assert NOT_WRITTEN in alone.caption
        folder = alone.path.parent
        assert {"labels.tif", "borders.png", "view.json"} <= {p.name for p in folder.iterdir()}
        standing = pictures.show(section.overlay())[0]
        assert NOT_WRITTEN not in standing.caption
        looked = job.look(mode="overlay", sections=[SECTION])
        assert standing.image.size == looked.pictures[0].image.size
        assert looked.pictures[0].number == looked["pictures"][0]["id"]
        assert looked["pictures"][0]["path"] == str(looked.pictures[0].path)
        assert pictures.show(standing) == [standing]
        where = standing.atlas_um()
        assert where.shape == (standing.image.height, standing.image.width, 3)
        assert np.allclose(where, looked.pictures[0].atlas_um(), equal_nan=True)
        again = pictures.saved(standing.number)
        assert again.path == standing.path and again.image.size == standing.image.size
        with pytest.raises(ToolError, match="not saved"):
            section.overlay().atlas_um()

        both = pictures.show([alone.image, standing.image])
        assert len(both) == 2 and both[1].number == both[0].number + 1
        of_saved = pictures.sheet([alone, standing], labels=["proposed", "as it stands"])
        tiled = pictures.show(of_saved)[0]
        recipe = json.loads((tiled.path.parent / "view.json").read_text(encoding="utf-8"))["recipe"]
        assert [tile["picture"] for tile in recipe["tiles"]] == [alone.number, standing.number]
        assert job.zoom(picture=tiled.number, box=[10, 30, 100, 120])["status"] == "ok"

        own = np.zeros((40, 60), dtype=np.float32)
        own[10:30, 20:40] = 7.0
        mine = pictures.show(
            pictures.sheet([own, own > 0, Image.new("RGB", (60, 40), "red")], labels=["a", "b"]),
            caption="three of my own",
            sections=[SECTION],
        )[0]
        assert "three of my own" in mine.caption and mine.path.is_file()
        assert np.asarray(array_tile(own)).max() == 255
        named = pictures.show(Image.new("RGB", (30, 20)), sections=[SECTION])[0]
        assert json.loads((named.path.parent / "view.json").read_text(encoding="utf-8"))[
            "sections"
        ] == [SECTION]
        moved = pictures.show(
            pictures.positioning_picture(
                list(POSITIONS), proposals=[job.section("s1").placed_at(0.17)]
            )
        )
        assert moved and all(NOT_WRITTEN in item.caption for item in moved)
        with pytest.raises(ToolError, match="1 to"):
            pictures.sheet([own] * (MAX_TILES + 1))
        with pytest.raises(ToolError, match="uint8"):
            pictures.sheet([np.zeros((2, 2, 2))])
        assert job.status()["rows"] == before
