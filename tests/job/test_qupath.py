"""QuPath in and out: a QuPath project's images come in at the pixel size set in QuPath, and a
job's atlas regions go back as annotations on the images QuPath opens, in their pixels."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np
import pytest
import tifffile
from PIL import Image

from langslice.core.atlas.ontology import ontology_of
from langslice.core.sections.reading import read_pixel_size_um
from langslice.job.converting import converted_from, section_images
from langslice.job.exports.qupath import REGIONS_FILE, SCRIPT_FILE, TOP_CLASS
from langslice.job.imports.qupath import MICROMETRE, read_qupath_project, uri_path
from langslice.job.project import propose_brains
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS, slab_job, write_sections

QUPATH_UM = 2.0
FIRST_ENTRY = 7


def calibrated(um: float) -> dict[str, Any]:
    """QuPath's ``serverBuilder.metadata`` with only a pixel size set."""
    size = {"value": um, "unit": MICROMETRE}
    return {"pixelCalibration": {"pixelWidth": size, "pixelHeight": size}}


def entry(
    entry_id: int,
    uri: str,
    *,
    series: int | None = None,
    um: float | None = None,
    builder: str = "uri",
) -> dict[str, Any]:
    """One image of a QuPath project as QuPath 0.5 writes it."""
    server: dict[str, Any] = {
        "builderType": builder,
        "uri": uri,
        "args": [] if series is None else ["--series", str(series)],
    }
    if um is not None:
        server["metadata"] = calibrated(um)
    return {
        "serverBuilder": server,
        "entryID": entry_id,
        "imageName": f"image {entry_id}",
        "metadata": {},
    }


def write_project(folder: Path, images: list[dict[str, Any]], *, uri: str = "") -> Path:
    """A ``project.qpproj`` listing *images*."""
    folder.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {
        "version": "0.5.1",
        "createTimestamp": 1,
        "modifyTimestamp": 1,
        "lastID": max(item["entryID"] for item in images),
        "images": images,
    }
    if uri:
        data["uri"] = uri
    path = folder / "project.qpproj"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_series(path: Path, planes: list[np.ndarray], um: float) -> None:
    """A multi-series OME-TIFF of RGB planes at *um* micrometres per pixel."""
    with tifffile.TiffWriter(path, ome=True) as tif:
        for index, plane in enumerate(planes):
            tif.write(
                plane,
                photometric="rgb",
                metadata={
                    "axes": "YXS",
                    "Name": f"scene {index}",
                    "PhysicalSizeX": um,
                    "PhysicalSizeY": um,
                },
            )


def test_a_qupath_project_lists_its_files_series_and_pixel_sizes(tmp_path: Path) -> None:
    """Each local image comes with its series and QuPath's pixel size; an OMERO image, a
    transformed image and a missing file are left out with why."""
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


def test_a_moved_qupath_project_finds_the_images_it_carried(tmp_path: Path) -> None:
    """A project moved together with the images inside its folder reads them where they are
    now, by where they sat beside the project before."""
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


def test_a_file_uri_names_the_local_file() -> None:
    """QuPath writes ``file:/C:/...`` on Windows and ``file:/home/...`` elsewhere; spaces come
    escaped."""
    assert uri_path("https://example.org/a.czi") is None
    assert uri_path(Path.cwd().joinpath("a b.czi").as_uri()) == Path.cwd() / "a b.czi"


def test_a_qupath_image_is_converted_at_the_pixel_size_set_in_qupath(tmp_path: Path) -> None:
    """Adding a QuPath project converts only the series each image names, at QuPath's pixel
    size, and the brain is the QuPath project."""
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
    one OME-TIFF and added from it: the job, the QuPath project and each section's entry id."""
    import langslice
    import langslice.verbs.jobs as jobs

    held = AllenSlab()
    make_context = jobs.context

    def context_on_held_atlas(*args: Any, **more: Any) -> Any:
        more["atlas_loader"] = lambda _name: held
        return make_context(*args, **more)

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
        mock.patch.object(jobs, "context", context_on_held_atlas),
        mock.patch.dict("os.environ", {"HOME": str(root), "USERPROFILE": str(root)}),
        langslice.create_job(
            Path(images[0]).parent,
            preprocess="none",
            tasks=["position", "transform", "nonlinear"],
            positions={converted: POSITIONS[name] for converted, name in sections.items()},
        ) as job,
    ):
        yield (
            job,
            project,
            {converted: FIRST_ENTRY + index for index, converted in enumerate(sections)},
        )


def features(collection: dict[str, Any]) -> list[dict[str, Any]]:
    """Every feature of a GeoJSON collection, the child objects included."""
    found: list[dict[str, Any]] = []
    pending = list(collection["features"])
    while pending:
        feature = pending.pop()
        found.append(feature)
        pending += feature["properties"].get("childObjects", [])
    return found


def test_the_regions_go_back_into_the_qupath_project_on_its_image_pixels(
    tmp_path: Path,
) -> None:
    """Each section's regions are written beside its image's data in the QuPath project it
    came from, with the script that loads them; every region is a closed outline in the
    image's own pixels that covers the region's pixels of the section's maps."""
    with qupath_job(tmp_path) as (job, project, entries):
        written = job.export("qupath")
        assert sorted(written.sections) == sorted(entries)
        assert (project.parent / "scripts" / SCRIPT_FILE).is_file()
        ontology = ontology_of(AllenSlab())
        for section, entry_id in entries.items():
            collection = json.loads(
                (project.parent / "data" / str(entry_id) / REGIONS_FILE).read_text("utf-8")
            )
            (top,) = collection["features"]
            assert top["properties"]["classification"] == TOP_CLASS
            maps = job.section_maps(section, full_resolution=True)
            height, width = maps.labels.shape
            checked = 0
            for feature in features(collection):
                properties = feature["properties"]
                if properties is top["properties"]:
                    continue
                side, acronym = properties["classification"]["names"]
                assert side in ("Left", "Right") and properties["name"] == acronym
                region = int(properties["measurements"]["ID"])
                mask = np.zeros((height, width), np.uint8)
                for polygon in feature["geometry"]["coordinates"]:
                    for ring in polygon:
                        points = np.asarray(ring)
                        assert np.array_equal(points[0], points[-1]) and len(points) >= 4
                        assert points.min() >= 0
                        assert (points[:, 0] <= width).all() and (points[:, 1] <= height).all()
                    outer = np.round(np.asarray(polygon[0]) - 0.5).astype(np.int32)
                    cv2.fillPoly(mask, [outer], 1)
                    for hole in polygon[1:]:
                        cv2.fillPoly(mask, [np.round(np.asarray(hole) - 0.5).astype(np.int32)], 0)
                if mask.sum() < 400:
                    continue
                ids = np.array([region, *ontology.descendants(region)])
                share = np.isin(maps.labels[mask > 0], ids).mean()
                assert share > 0.85, (section, properties["name"], share)
                checked += 1
            assert checked >= 3


def test_sections_from_no_qupath_project_get_one_of_their_own(tmp_path: Path) -> None:
    """Without a QuPath source the export writes a QuPath project of the section images; a
    second export keeps each image's entry."""
    with slab_job(positions=POSITIONS) as job:
        first = job.export("qupath")
        project = Path(first.path)
        assert project.name == "project.qpproj" and project.parent.name == "qupath"
        listed = json.loads(project.read_text(encoding="utf-8"))
        assert [image["imageName"] for image in listed["images"]] == list(POSITIONS)
        for image in listed["images"]:
            source = uri_path(image["serverBuilder"]["uri"])
            assert source is not None and source.is_file()
            assert (project.parent / "data" / str(image["entryID"]) / REGIONS_FILE).is_file()
        job.export("qupath")
        again = json.loads(project.read_text(encoding="utf-8"))
        assert [image["entryID"] for image in again["images"]] == [
            image["entryID"] for image in listed["images"]
        ]
