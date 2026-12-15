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
from langslice.core.atlas.regions import RegionSet
from langslice.core.pictures.sheet import MAX_TILES
from langslice.core.refusal import RefusalCode, RefusedError
from langslice.job.picture import Picture, array_tile
from langslice.job.pictures import NOT_WRITTEN
from tests.allen_slab import in_region, plane_labels
from tests.refusals import refused
from tests.slab_job import POSITIONS, fit_affine, slab_job

SECTION = "s0.png"


def test_a_script_reaches_the_atlas_and_a_section_from_the_job() -> None:
    with slab_job(positions=POSITIONS) as job:
        atlas, section = job.atlas, job.section("s0")
        assert section.id == SECTION and [held.id for held in job.sections] == list(POSITIONS)
        assert section.position_mm == POSITIONS[SECTION] and section.affine is None
        assert atlas.name and atlas.slicing == "coronal" and len(atlas.shape) == 3
        assert "template" in atlas.images and atlas.volume("annotation").shape == atlas.shape
        found = atlas.find("ctx")
        assert isinstance(found, RegionSet) and found.acronyms == ("CTX", "CTXpl", "CTXsp")
        assert found.ids.dtype == np.int64 and found.entries[0].root in found.ids
        assert atlas.regions("ctx").acronyms == ("CTX",)
        assert atlas.regions(found.entries[0].root).acronyms == ("CTX",)
        assert atlas.regions("striatum").acronyms == ("STR",)
        assert atlas.regions("Lateral Ventricle").acronyms == ("VL",)
        root = atlas.regions("root")
        assert root.depths == (0,) and root.parents().names == ()
        assert "VS" in root.children() and atlas.regions("VL").parents().names == ("VS",)
        ventricles = atlas.regions("VS").descendants()
        assert ventricles.names == ("VL", "V3", "AQ", "V4", "c", "SEZ", "chpl", "V4r")
        assert atlas.regions("VL").ancestors().names == ("VS", "root")
        assert atlas.regions("VL").leaves().names == ("SEZ", "chpl")
        assert atlas.regions(["SEZ", "chpl"]).cover().names == ("VL",)
        leaves = atlas.regions("VS").leaves()
        assert leaves.names == ("V3", "AQ", "c", "SEZ", "chpl", "V4r")
        assert atlas.regions(list(leaves.names)).cover().names == ("VS",)
        assert (root.children() - atlas.regions("VS")).names == tuple(
            name for name in root.children().names if name != "VS"
        )
        labels = np.array([[0, int(atlas.regions("VL").entries[0].root)]])
        assert atlas.regions("VS").partition_of(labels).tolist() == [
            [0, int(atlas.regions("VS").entries[0].root)]
        ]
        with pytest.raises(RefusedError) as bad_structure:
            atlas.regions("ctz")
        assert bad_structure.value.code == RefusalCode.NOT_FOUND
        assert "CTX" in str(bad_structure.value)
        with pytest.raises(RefusedError) as no_partition:
            atlas.partition("summary_structures")
        assert no_partition.value.code == RefusalCode.NOT_FOUND
        assert "allen_mouse_25um" in str(no_partition.value)
        in_sec = atlas.find("ctx", section=SECTION)
        assert in_sec.names == ("CTX", "CTXpl", "CTXsp")
        assert atlas.find("ctx", section=section).names == in_sec.names
        assert atlas.placement_of([1.0, 0.0, 0.0], [100.0, 0.0, 0.0])["position_mm"] == 0.1
        assert section.image_names and section.raster().array.ndim == 3
        assert not hasattr(section, "working_rgb")
        assert not hasattr(section, "working_grid")
        assert not hasattr(section, "raw_plane")
        assert np.array_equal(
            section.plane.sample("annotation"),
            atlas.planes(POSITIONS[SECTION]).sample("annotation"),
        )
        frame = section.frame()
        points = section.to_atlas_um([[10.0, 10.0]])
        assert points.shape == (1, 3)
        assert points[0, 0] == pytest.approx(POSITIONS[SECTION] * 1000.0)
        assert (points[0, 1:] > 0.0).all() and (points[0, 1:] < 6000.0).all()
        with pytest.raises(RefusedError, match="grid is one of") as bad_grid:
            section.to_atlas_um([[10.0, 10.0]], grid="canvas")
        assert bad_grid.value.code == RefusalCode.BAD_ARGUMENT
        assert isinstance(frame.plane, AtlasPlanes) and frame.plane.batch_shape == ()
        assert float(frame.plane.position_mm) == frame.position_mm
        assert np.array_equal(frame.plane.sample("annotation"), frame.atlas["annotation"])
        assert np.array_equal(frame.plane.sample("template"), frame.atlas["template"])
        held = atlas.planes(sections=list(POSITIONS))
        assert held.batch_shape == (3,)
        assert np.allclose(held.position_mm, list(POSITIONS.values()))
        assert np.array_equal(held[0].sample("annotation"), frame.atlas["annotation"])
        depths = np.array([0.0, 0.05, 0.1])
        table = atlas.planes(depths[:, None], pitch_deg=np.array([0.0, 3.0])[None, :])
        regions = atlas.regions(["CTX", "CTX:left", "STR"])
        assert isinstance(regions, RegionSet)
        areas = table.areas_mm2(regions)
        assert areas.shape == (3, 2, 3) and (areas[..., 1] < areas[..., 0]).all()
        striatum = atlas.regions(["STR", "STR:left", "STR:right"])
        voxel_mm2 = 0.05**2
        for depth_mm, expected in ((0.5, (15.1875, 7.6025, 7.585)), (1.5, (7.67, 3.8325, 3.8375))):
            sided = np.asarray(atlas.planes(depth_mm).areas_mm2(striatum))
            full = int(in_region(plane_labels(round(depth_mm / 0.05)), "STR").sum()) * voxel_mm2
            assert sided.tolist() == pytest.approx(list(expected))
            assert sided[0] == pytest.approx(full)
        with pytest.raises(RefusedError) as unknown:
            atlas.regions(["Nope"])
        assert unknown.value.code == RefusalCode.NOT_FOUND
        with pytest.raises(RefusedError) as sided:
            atlas.regions(["CTX:port"])
        assert sided.value.code == RefusalCode.BAD_ARGUMENT
        for wrong in ({}, {"position_mm": 0.1, "sections": [SECTION]}, {"position_mm": np.nan}):
            with pytest.raises(RefusedError) as unknown:
                atlas.planes(**wrong)
            assert unknown.value.code == RefusalCode.BAD_ARGUMENT


@pytest.mark.slow
def test_the_atlas_lands_on_the_sections_grid_through_a_proposals_matrix() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        section = job.section(SECTION)
        frame = section.frame()
        height, width = frame.image.shape[:2]
        stored = frame.fit_to_native()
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
                int((on_section > 0).sum()) - int(inside.sum()) / abs(np.linalg.det(stored[:2, :2]))
            )
            < 0.05 * (on_section > 0).sum()
        )
        with refused(RefusalCode.BAD_ARGUMENT, match="2x3"):
            frame.native_xy(np.eye(2))


@pytest.mark.slow
def test_a_script_tiles_candidates_and_saves_what_it_shows() -> None:
    with slab_job(positions=POSITIONS) as job:
        fit_affine(job, [SECTION])
        pictures = job.pictures
        before = job.status()["rows"]
        candidates = [POSITIONS[SECTION] + step for step in (0.0, 0.05)]
        section = job.section(SECTION)
        tiles = [section.placed_at(mm).picture() for mm in candidates]
        sheet = pictures.sheet(tiles, labels=[f"{mm:.2f} mm" for mm in candidates], title="depths")
        assert all(tile.number is None and tile.path is None for tile in tiles)
        saved = pictures.show(sheet)
        assert len(saved) == 1 and isinstance(saved[0], Picture)
        assert saved[0].path.is_file() and saved[0].number > 0
        assert NOT_WRITTEN in saved[0].caption and f"{candidates[1]:.2f} mm" in saved[0].caption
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
        with refused(RefusalCode.PRECONDITION, match="not saved"):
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
        pages = pictures.sheets([own] * (MAX_TILES + 1))
        assert [page.caption.split(":")[0] for page in pages] == [
            f"{MAX_TILES + 1} pictures, page 1 of 2",
            f"{MAX_TILES + 1} pictures, page 2 of 2",
        ]
        with refused(RefusalCode.BAD_ARGUMENT, match="at least one"):
            pictures.sheet([])
        with refused(RefusalCode.BAD_ARGUMENT, match="uint8"):
            pictures.sheet([np.zeros((2, 2, 2))])
        assert job.status()["rows"] == before


def test_raster_frames_tissue_mask_fit_frame_maps_and_from_grid() -> None:
    with slab_job(
        positions=POSITIONS, orientation={SECTION: {"rotation_deg": 90, "flip": True}}
    ) as job:
        turned = job.section(SECTION).adjusted(rotate_deg=5.0, scale=(1.05, 1.0))
        assert job.write([turned]).ok
        section = job.section(SECTION)
        frame = section.frame()
        fit_h, fit_w = frame.image.shape[:2]
        assert section.fit_size == (fit_w, fit_h)
        assert section.fit_um_per_px == pytest.approx(frame.fit_um_per_px)
        assert frame.fit_um_per_px > 0.0

        assert frame.placement is not None and frame.linear is frame.placement
        mm_per_px = frame.fit_um_per_px / 1000.0
        assert np.array_equal(frame.fit_to_native(), frame.placement.pixels_to_plane(mm_per_px))
        assert np.allclose(
            frame.fit_to_native(frame.identity) @ frame.identity.plane_to_pixels(mm_per_px),
            np.eye(3),
            atol=1e-9,
        )

        strided = frame.native_xy(stride=2)
        assert np.allclose(strided, frame.native_xy()[::2, ::2])
        with refused(RefusalCode.BAD_ARGUMENT):
            frame.native_xy(warp="bogus")
        with refused(RefusalCode.BAD_ARGUMENT):
            frame.native_xy(stride=0)

        r_small = section.raster(long_edge=40)
        r_um = section.raster(um_per_px=frame.fit_um_per_px * 2.0)
        r_raw = section.raster(raw=True, oriented=False)
        r_chan = section.raster(section.channels[0], oriented=False)
        assert not hasattr(r_small, "to_section_px")
        assert not hasattr(r_small, "from_section_px")
        assert max(r_small.array.shape[:2]) == 40 and r_small.oriented is True
        assert r_um.oriented is True and r_um.um_per_px is not None
        assert r_raw.oriented is False and r_chan.oriented is False
        assert r_raw.array.shape[:2] == (section.file_size[1], section.file_size[0])
        assert r_chan.array.shape[:2] == r_raw.array.shape[:2]
        for held in (r_small, r_um, r_raw, r_chan):
            assert np.allclose(held.to_file @ held.from_file, np.eye(3), atol=1e-9)
            assert np.allclose(held.to_fit @ held.from_fit, np.eye(3), atol=1e-9)
        assert np.allclose(
            r_small.to_file @ r_small.from_fit,
            r_raw.to_file @ r_raw.from_fit,
            atol=1e-9,
        )
        assert r_raw.mask_to_section_px(np.ones((4, 5), dtype=np.uint8)).shape == (4, 5)
        with refused(RefusalCode.BAD_ARGUMENT):
            section.raster(long_edge=40, um_per_px=20.0)
        with refused(RefusalCode.BAD_ARGUMENT):
            section.raster(section.channels[0], images=[section.channels[0]])

        tm_fit = section.tissue_mask()
        tm_work = section.tissue_mask(grid="working")
        tm_raster = section.tissue_mask(grid=r_small)
        tm_soft = section.tissue_mask(soft=True)
        assert tm_fit.dtype == np.bool_ and tm_fit.shape == (fit_h, fit_w)
        assert tm_work.dtype == np.bool_ and tm_work.shape == r_raw.array.shape[:2]
        assert tm_raster.dtype == np.bool_ and tm_raster.shape == r_small.array.shape[:2]
        assert tm_soft.dtype == np.float32 and tm_soft.shape == (fit_h, fit_w)
        assert np.array_equal(tm_fit, tm_soft >= 0.5)
        centre_row, centre_col = fit_h // 2, fit_w // 2
        assert tm_fit[centre_row, centre_col] and not tm_fit[0, 0] and not tm_fit[-1, -1]
        assert 0.3 < tm_fit.mean() < 0.9
        raster_rows, raster_cols = tm_raster.shape
        assert tm_raster[raster_rows // 2, raster_cols // 2] and not tm_raster[0, 0]
        assert 0.3 < tm_raster.mean() < 0.9
        with pytest.raises(RefusedError) as bad_img:
            section.tissue_mask(image="no_such_image")
        assert bad_img.value.code == RefusalCode.NOT_FOUND
        with pytest.raises(RefusedError) as bad_grid:
            section.tissue_mask(grid="invalid")
        assert bad_grid.value.code == RefusalCode.BAD_ARGUMENT

        moved = frame.fit_to_native()[:2].copy()
        moved[0, 2] += 2.5
        moved_3 = np.vstack([moved, [0.0, 0.0, 1.0]])
        for raster in (r_small, r_raw):
            m_raster = (moved_3 @ raster.to_fit)[:2]
            prop = section.transform_from(m_raster, from_grid=raster, digest=frame.digest)
            assert np.allclose(prop.matrix, moved, atol=1e-6)
        prop3 = section.transform_from(moved_3, digest=frame.digest)
        assert np.allclose(prop3.matrix, moved, atol=1e-6)
        with refused(RefusalCode.BAD_ARGUMENT):
            section.transform_from(moved, from_grid="oriented")

        expected_xy = frame.native_xy(moved)
        for raster in (r_small, r_raw):
            rh, rw = raster.array.shape[:2]
            ry, rx = np.mgrid[0:rh, 0:rw].astype(np.float64)
            m_r = (moved_3 @ raster.to_fit)[:2]
            r_xy = np.stack(
                [
                    m_r[0, 0] * rx + m_r[0, 1] * ry + m_r[0, 2],
                    m_r[1, 0] * rx + m_r[1, 1] * ry + m_r[1, 2],
                ],
                axis=-1,
            )
            prop_def = section.deformation_from(r_xy, from_grid=raster, digest=frame.digest)
            assert np.allclose(prop_def.map, expected_xy, atol=1e-5)
        rh, rw = r_small.array.shape[:2]
        ry, rx = np.mgrid[0:rh, 0:rw].astype(np.float64)
        m_small = (moved_3 @ r_small.to_fit)[:2]
        small_xy = np.stack(
            [
                m_small[0, 0] * rx + m_small[0, 1] * ry + m_small[0, 2],
                m_small[1, 0] * rx + m_small[1, 1] * ry + m_small[1, 2],
            ],
            axis=-1,
        )
        prop_ori = section.deformation_from(small_xy, from_grid="oriented", digest=frame.digest)
        assert np.allclose(prop_ori.map, expected_xy, atol=1e-5)

        written = job.write([prop_ori])
        assert SECTION in written.written
        frame_warped = job.section(SECTION).frame()
        assert np.allclose(frame_warped.native_xy(warp="applied"), expected_xy, atol=1e-3)
        assert np.allclose(
            frame_warped.native_xy(warp="linear"), frame.native_xy(warp="linear"), atol=1e-5
        )
        assert np.allclose(
            frame_warped.native_xy(warp="applied", stride=2),
            frame_warped.native_xy(warp="applied")[::2, ::2],
        )
        other_raster = job.section("s1.png").raster(long_edge=40)
        with refused(RefusalCode.BAD_ARGUMENT):
            section.transform_from(moved, from_grid=other_raster)
        with refused(RefusalCode.BAD_ARGUMENT):
            section.deformation_from(small_xy, from_grid=other_raster)
        with refused(RefusalCode.BAD_ARGUMENT):
            section.deformation_from(np.zeros((3, 3, 2)), from_grid=r_small)
