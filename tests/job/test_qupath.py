"""QuPath in and out: a QuPath project's images come in at the pixel size set in QuPath, and a
job's atlas regions go back into the project as ABBA writes them, on the images QuPath opens,
in their pixels."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import tifffile
from PIL import Image
from roifile import roiread

from langslice.core.atlas.ontology import ontology_of
from langslice.core.geometry.thin_plate import ThinPlateKernel
from langslice.core.sections.reading import read_pixel_size_um
from langslice.job.converting import converted_from, section_images
from langslice.job.exports.placed import QuPathFacts
from langslice.job.exports.qupath import (
    atlas_name,
    ontology_file,
    roi_set_file,
    transform_file,
)
from langslice.job.imports.qupath import MICROMETRE, read_qupath_project, uri_path
from langslice.job.project import propose_brains
from tests.allen_slab import AllenSlab
from tests.slab_job import (
    PIXEL_SIZE_UM,
    POSITIONS,
    jobs_on,
    place_affine,
    slab_job,
    write_sections,
)

QUPATH_UM = 2.0
FIRST_ENTRY = 7


def entry(
    entry_id: int,
    uri: str,
    *,
    series: int | None = None,
    um: float | None = None,
    builder: str = "uri",
) -> dict[str, Any]:
    """One image of a QuPath project as QuPath 0.5 writes it."""
    server: dict[str, Any] = {"builderType": builder, "uri": uri, "args": []}
    if series is not None:
        server["args"] = ["--series", str(series)]
    if um is not None:
        size = {"value": um, "unit": MICROMETRE}
        server["metadata"] = {"pixelCalibration": {"pixelWidth": size, "pixelHeight": size}}
    return {"serverBuilder": server, "entryID": entry_id, "imageName": f"image {entry_id}"}


def write_project(folder: Path, images: list[dict[str, Any]], *, uri: str = "") -> Path:
    """A ``project.qpproj`` listing *images*."""
    folder.mkdir(parents=True, exist_ok=True)
    data = {"version": "0.5.1", "lastID": max(item["entryID"] for item in images)}
    path = folder / "project.qpproj"
    path.write_text(json.dumps({**data, "images": images, **({"uri": uri} if uri else {})}))
    return path


def write_series(path: Path, planes: list[np.ndarray], um: float) -> None:
    """A multi-series OME-TIFF of RGB planes at *um* micrometres per pixel."""
    with tifffile.TiffWriter(path, ome=True) as tif:
        for plane in planes:
            sizes = {"PhysicalSizeX": um, "PhysicalSizeY": um}
            tif.write(plane, photometric="rgb", metadata={"axes": "YXS", **sizes})


def test_a_qupath_project_lists_its_files_series_and_pixel_sizes(tmp_path: Path) -> None:
    slide = tmp_path / "images" / "slide.ome.tif"
    slide.parent.mkdir()
    write_series(slide, [np.zeros((40, 50, 3), np.uint8)] * 3, 0.5)
    plain = tmp_path / "images" / "plain.png"
    Image.fromarray(np.zeros((30, 30), np.uint8)).save(plain)
    project = write_project(
        tmp_path / "qp",
        [
            entry(1, slide.as_uri(), series=2, um=QUPATH_UM),
            entry(2, "https://omero.example.org/webclient/?show=image-12"),
            entry(3, (tmp_path / "gone.czi").as_uri()),
            entry(4, slide.as_uri(), builder="rotated"),
            entry(5, plain.as_uri()),
        ],
    )
    read = read_qupath_project(project.parent)
    assert [
        (image.entry_id, Path(image.path), image.series, image.pixel_size_um)
        for image in read.images
    ] == [(1, slide, 2, QUPATH_UM), (5, plain, None, None)]
    assert [(item["name"], item["reason"]) for item in read.skipped] == [
        ("image 2", "not a file on this computer"),
        ("image 3", f"{tmp_path / 'gone.czi'} is missing"),
        ("image 4", "transformed in QuPath"),
    ]


def test_a_moved_qupath_project_finds_its_images_by_their_file_uris(tmp_path: Path) -> None:
    before = tmp_path / "old" / "qp"
    now = tmp_path / "new" / "qp"
    image = now / "images" / "a.png"
    image.parent.mkdir(parents=True)
    Image.fromarray(np.zeros((20, 20), np.uint8)).save(image)
    project = write_project(
        now,
        [entry(1, (before / "images" / "a.png").as_uri())],
        uri=(before / "project.qpproj").as_uri(),
    )
    (found,) = read_qupath_project(project).images
    assert Path(found.path) == image
    assert uri_path("https://example.org/a.czi") is None
    assert uri_path(Path.cwd().joinpath("a b.czi").as_uri()) == Path.cwd() / "a b.czi"


def test_a_qupath_image_is_converted_at_the_pixel_size_set_in_qupath(tmp_path: Path) -> None:
    slide = tmp_path / "slide.ome.tif"
    planes = [np.full((40 + 10 * index, 50, 3), 40 * index, np.uint8) for index in range(3)]
    write_series(slide, planes, 0.5)
    project = write_project(
        tmp_path / "Mouse 3", [entry(9, slide.as_uri(), series=1, um=QUPATH_UM)]
    )
    found = section_images([str(project.parent)], tmp_path / "converted")
    (path,) = found.images
    with tifffile.TiffFile(path) as tif:
        assert tif.series[0].shape == (50, 50, 3)
    assert read_pixel_size_um(path) == pytest.approx(QUPATH_UM)
    held = converted_from(path)
    assert held is not None and held.qupath_entry == 9 and held.scene == 1
    assert Path(held.qupath_project) == project
    assert list(propose_brains(found.images)) == ["Mouse 3"]


@contextmanager
def qupath_job(root: Path) -> Iterator[tuple[Any, Path, dict[str, int]]]:
    """A job on the slab's three sections, listed in a QuPath project as the three series of
    one OME-TIFF and added from it."""
    import langslice

    pngs = root / "pngs"
    write_sections(pngs)
    names = list(POSITIONS)
    slide = root / "slide.ome.tif"
    write_series(slide, [np.asarray(Image.open(pngs / name)) for name in names], 1.0)
    project = write_project(
        root / "qupath",
        [
            entry(FIRST_ENTRY + index, slide.as_uri(), series=index, um=PIXEL_SIZE_UM)
            for index in range(len(names))
        ],
    )
    images = section_images([str(project)], root / "converted").images
    sections = {Path(path).name: name for path, name in zip(images, names, strict=True)}
    with (
        jobs_on(AllenSlab(), root),
        langslice.create_job(
            Path(images[0]).parent,
            tasks=["position", "transform", "nonlinear"],
            positions={converted: POSITIONS[name] for converted, name in sections.items()},
        ) as job,
    ):
        yield (
            job,
            project,
            {converted: FIRST_ENTRY + index for index, converted in enumerate(sections)},
        )


def roi_masks(path: Path, size: tuple[int, int]) -> dict[str, np.ndarray]:
    """Each ROI of an ImageJ ROI set by name, filled on an image of *size* ``(width, height)``
    (a composite ROI's rings even-odd, as ImageJ fills them)."""
    width, height = size
    with zipfile.ZipFile(path) as archive:
        entries = archive.namelist()
    rois = roiread(path)
    assert isinstance(rois, list)
    assert entries == [f"{roi.name}.roi" for roi in rois]
    masks: dict[str, np.ndarray] = {}
    for roi in rois:
        rings = roi.coordinates(multi=True)
        mask = np.zeros((height, width), np.uint8)
        for ring in rings:
            points = np.asarray(ring, dtype=np.float64)
            assert len(points) >= 3
            assert points.min() >= 0
            assert (points[:, 0] <= width).all() and (points[:, 1] <= height).all()
            filled = np.zeros_like(mask)
            cv2.fillPoly(filled, [np.round(points - 0.5).astype(np.int32)], 1)
            mask ^= filled
        masks[str(roi.name)] = mask
    return masks


def atlas_to_pixel(record: dict[str, Any], atlas_mm: np.ndarray) -> np.ndarray:
    """Points of the atlas (x, y, z millimetres) through the transform file's chain, as ABBA's
    QuPath extension reads it."""
    assert record["type"] == "InvertibleRealTransformSequence"
    points = np.asarray(atlas_mm, dtype=np.float64)
    for index in range(record["size"]):
        step = record[f"realTransform_{index}"]
        if step["type"] == "AffineTransform3D":
            matrix = np.asarray(step["affinetransform3d"]).reshape(3, 4)
            points = points @ matrix[:, :3].T + matrix[:, 3]
            continue
        assert step["type"] == "InvertibleWrapped2DTransformAs3D"
        inner = step["wrappedTransform"]
        assert inner["type"] == "WrappedIterativeInvertibleRealTransform"
        spline = inner["wrappedTransform"]
        assert spline["type"] == "ThinplateSplineTransform"
        source, target = np.asarray(spline["srcPts"]).T, np.asarray(spline["tgtPts"]).T
        kernel = ThinPlateKernel(source, target, max_points=len(source))
        points = np.column_stack([kernel.forward(points[:, :2]), points[:, 2]])
    return points


def check_entry(job: Any, section: str, folder: Path, atlas: str) -> None:
    """One section's ROI set and transform in its image's data folder."""
    ontology = ontology_of(AllenSlab())
    maps = job.section_maps(section, full_resolution=True)
    height, width = maps.labels.shape
    masks = roi_masks(folder / roi_set_file(atlas), (width, height))
    assert {"Left", "Right"} <= set(masks)
    ids = {int(name) for name in masks if name not in ("Left", "Right")}
    assert len(ids) == len(masks) - 2
    for region in ids:
        assert set(ontology.ancestors(region)) <= ids
    assert not (masks["Left"] & masks["Right"]).any()
    assert (masks["Left"] | masks["Right"])[maps.labels > 0].mean() > 0.97
    checked = 0
    for region in ids:
        mask = masks[str(region)]
        if mask.sum() < 400:
            continue
        held = np.array([region, *ontology.descendants(region)])
        share = np.isin(maps.labels[mask > 0], held).mean()
        assert share > 0.85, (section, region, share)
        checked += 1
    assert checked >= 3
    record = json.loads((folder / transform_file(atlas)).read_text("utf-8"))
    rows, cols = np.nonzero(maps.labels > 0)
    picked = np.linspace(0, len(rows) - 1, 200).astype(int)
    rows, cols = rows[picked], cols[picked]
    atlas_mm = maps.coords[rows, cols][:, ::-1] / 1000.0
    landed = atlas_to_pixel(record, atlas_mm)
    assert np.abs(landed[:, 0] - (cols + 0.5)).max() < 0.5
    assert np.abs(landed[:, 1] - (rows + 0.5)).max() < 0.5
    assert np.abs(landed[:, 2]).max() < 0.5


def check_ontology(project: Path, atlas: str) -> None:
    """The ontology beside the project as ABBA writes it."""
    record = json.loads((project.parent / ontology_file(atlas)).read_text("utf-8"))
    assert record["name"] == atlas and record["namingProperty"] == "acronym"
    ontology = ontology_of(AllenSlab())
    seen: list[int] = []
    pending = [(record["root"], 0)]
    while pending:
        node, parent = pending.pop()
        sid = node["id"]
        seen.append(sid)
        assert ontology.parent[sid] == parent
        assert node["data"] == {
            "name": ontology.name[sid],
            "acronym": ontology.acronym[sid],
            "id": str(sid),
        }
        assert node["color"] == [*ontology.colour[sid], 255]
        pending += [(child, sid) for child in node["children"]]
    assert sorted(seen) == sorted(ontology.parent)


def test_the_regions_go_back_into_the_qupath_project_on_its_image_pixels(
    tmp_path: Path,
) -> None:
    with qupath_job(tmp_path) as (job, project, entries):
        written = job.export("qupath")
        assert sorted(written.sections) == sorted(entries)
        atlas = atlas_name(AllenSlab())
        facts = written.facts
        assert isinstance(facts, QuPathFacts) and facts.atlas == atlas and not facts.no_transform
        check_ontology(project, atlas)
        for section, entry_id in entries.items():
            check_entry(job, section, project.parent / "data" / str(entry_id), atlas)


def test_sections_from_no_qupath_project_get_one_whose_warped_transform_follows_the_warp() -> None:
    section = "s1.png"
    with slab_job(positions=POSITIONS) as job:
        place_affine(job, [section])
        fit = job.section(section)
        width, height = fit.fixed_size
        cols, rows = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
        points = np.stack([cols, rows, np.ones_like(cols)], axis=-1)
        native = (points @ np.vstack([fit.fixed_to_moving, [0.0, 0.0, 1.0]]).T)[..., :2]
        away = (cols - 0.5 * width) ** 2 + (rows - 0.4 * height) ** 2
        native[..., 0] += 2.0 * np.exp(-away / (2.0 * (width / 6.0) ** 2))
        stored = job.write([fit.deformation_from(native.astype(np.float32), note="bump")])
        assert section in stored.written, stored
        written = job.export("qupath")
        facts = written.facts
        assert isinstance(facts, QuPathFacts) and set(facts.warp_error_um) == {section}
        project = Path(written.path)
        assert project.name == "project.qpproj" and project.parent.name == "qupath"
        listed = json.loads(project.read_text(encoding="utf-8"))["images"]
        assert [image["imageName"] for image in listed] == list(POSITIONS)
        for image in listed:
            source = uri_path(image["serverBuilder"]["uri"])
            assert source is not None and source.is_file()
            folder = project.parent / "data" / str(image["entryID"])
            assert (folder / roi_set_file(facts.atlas)).is_file()
            if image["imageName"] == section:
                record = json.loads((folder / transform_file(facts.atlas)).read_text("utf-8"))
                assert record["size"] == 3
                check_entry(job, section, folder, facts.atlas)
        job.export("qupath")
        again = json.loads(project.read_text(encoding="utf-8"))["images"]
        assert [image["entryID"] for image in again] == [image["entryID"] for image in listed]
