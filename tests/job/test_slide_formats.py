"""Slides are converted when images are added: each scene becomes a pyramidal OME-TIFF with its
pixel size, beside the project or job, and the original is never touched. A format read a window
at a time keeps a working copy and reads its full resolution from the slide; the others keep a
full copy.

The slides here are written by the test (multi-scene OME-TIFF, an Aperio SVS); the readers of
the other formats are checked on real files by ``tests/real/test_slide_files.py``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from langslice.core.refusal import RefusedError
from langslice.core.sections.native import read_original
from langslice.core.sections.reading import read_pixel_size_um, read_working_pages
from langslice.core.sections.slides import (
    Pyramid,
    is_slide,
    level_sizes,
    open_slide,
    section_scenes,
    slide_scenes,
    working_level,
    write_scene,
)
from langslice.job.converting import (
    CONVERTED_DIR,
    RECORD_FILE,
    WORKING_DIR,
    converted_from,
    folder_images,
    full_copy,
    has_slides,
    original_scene,
    read_record,
    section_images,
)
from langslice.job.project import propose_brains

PIXEL_UM = 0.65
SMALL = Pyramid(tile_px=64, smallest_edge_px=64, strip_rows=96)


def tissue(height: int, width: int, seed: int) -> np.ndarray:
    """A 16-bit fluorescence plane: a bright ellipse on a dim, noisy background."""
    rows, cols = np.mgrid[0:height, 0:width]
    inside = ((rows - height / 2) / (height / 2.6)) ** 2 + ((cols - width / 2) / (width / 2.4)) ** 2
    noise = np.random.default_rng(seed).integers(0, 200, size=(height, width))
    return (np.where(inside < 1, 30000, 800) + noise).astype(np.uint16)


def write_ome_slide(path: Path, sizes: list[tuple[int, int]], names: list[str]) -> list[np.ndarray]:
    """A multi-scene OME-TIFF of two-channel planes, one scene per size, at :data:`PIXEL_UM`."""
    planes = []
    with tifffile.TiffWriter(path, ome=True) as tif:
        for index, ((height, width), name) in enumerate(zip(sizes, names, strict=True)):
            plane = np.stack([tissue(height, width, index), tissue(height, width, index + 9)])
            planes.append(plane)
            tif.write(
                plane,
                metadata={
                    "axes": "CYX",
                    "Name": name,
                    "PhysicalSizeX": PIXEL_UM,
                    "PhysicalSizeY": PIXEL_UM,
                    "Channel": {"Name": ["DAPI", "FITC"]},
                },
            )
    return planes


def write_svs(path: Path, height: int, width: int) -> np.ndarray:
    """An Aperio SVS: a tiled RGB TIFF whose description gives the microns per pixel."""
    rows, cols = np.mgrid[0:height, 0:width]
    rgb = np.stack(
        [(rows * 255 // height), (cols * 255 // width), np.full_like(rows, 128)], axis=-1
    ).astype(np.uint8)
    description = (
        f"Aperio Image Library v12.0.0\r\n{width}x{height} [0,0 {width}x{height}] (64x64) "
        "RAW|AppMag = 20|MPP = 0.4990"
    )
    tifffile.imwrite(path, rgb, tile=(64, 64), photometric="rgb", description=description)
    return rgb


def full_resolution(path: str) -> tuple[np.ndarray, list[tuple[int, ...]], dict[str, str]]:
    """A converted file's full-resolution pixels, each level's shape and its OME image's name
    and channels."""
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        shapes = [tuple(level.shape) for level in series.levels]
        data = series.levels[0].asarray()
        ome = tif.ome_metadata or ""
    import xml.etree.ElementTree as ElementTree

    root = ElementTree.fromstring(ome)
    space = {"ome": root.tag.split("}")[0].strip("{")}
    image = root.find("ome:Image", space)
    assert image is not None
    channels = [item.get("Name", "") for item in image.iter(f"{{{space['ome']}}}Channel")]
    return data, shapes, {"name": image.get("Name", ""), "channels": ",".join(channels)}


def test_each_scene_of_a_slide_becomes_its_own_section_with_its_pixel_size(
    tmp_path: Path,
) -> None:
    """A two-scene OME-TIFF gives two section files, each the scene's pixels exactly at full
    resolution, a pyramid down to the smallest edge, the scene's name and channel names, and
    the slide's pixel size; the slide itself is left as it was."""
    slide = tmp_path / "slides" / "Brain1_slide.ome.tif"
    slide.parent.mkdir()
    planes = write_ome_slide(slide, [(300, 420), (180, 250)], ["Region A", "Region B"])
    before = slide.read_bytes()
    assert is_slide(slide) and has_slides([str(slide)])
    scenes = slide_scenes(slide)
    assert [scene.name for scene in scenes] == ["Region A", "Region B"]
    assert [scene.size for scene in scenes] == [(420, 300), (250, 180)]
    assert all(scene.pixel_size_um == pytest.approx(PIXEL_UM) for scene in scenes)

    found = section_images([str(slide)], tmp_path / CONVERTED_DIR)
    assert not found.skipped
    assert [Path(path).name for path in found.images] == [
        "Brain1_slide_s01.ome.tif",
        "Brain1_slide_s02.ome.tif",
    ]
    for path, plane, name in zip(found.images, planes, ["Region A", "Region B"], strict=True):
        data, shapes, ome = full_resolution(path)
        assert np.array_equal(data, plane)
        assert shapes[0] == plane.shape
        assert ome == {"name": name, "channels": "DAPI,FITC"}
        assert read_pixel_size_um(path) == pytest.approx(PIXEL_UM)
        held = converted_from(path)
        assert held is not None and Path(held.source) == slide
    assert slide.read_bytes() == before


def test_a_converted_slide_is_reused_until_the_slide_changes(tmp_path: Path) -> None:
    """Adding the same slide again reads the record and writes nothing; a slide written again
    is converted again."""
    slide = tmp_path / "s.ome.tif"
    write_ome_slide(slide, [(120, 160), (100, 140)], ["a", "b"])
    first = section_images([str(slide)], tmp_path / "out")
    stamps = [os.stat(path).st_mtime_ns for path in first.images]
    again = section_images([str(slide)], tmp_path / "out")
    assert again.images == first.images
    assert [os.stat(path).st_mtime_ns for path in again.images] == stamps
    record = read_record(Path(first.images[0]).parent)
    assert record is not None and len(record.files) == 2
    write_ome_slide(slide, [(130, 170), (100, 140)], ["a", "b"])
    changed = section_images([str(slide)], tmp_path / "out")
    data, _shapes, _ome = full_resolution(changed.images[0])
    assert data.shape == (2, 130, 170)


def test_an_aperio_slide_is_read_with_its_microns_per_pixel(tmp_path: Path) -> None:
    """An SVS is one RGB scene at its MPP, converted to the same colours."""
    svs = tmp_path / "CMU.svs"
    rgb = write_svs(svs, 200, 260)
    reader = open_slide(svs)
    try:
        (scene,) = reader.scenes
        assert scene.rgb and scene.size == (260, 200)
        assert scene.pixel_size_um == pytest.approx(0.499)
    finally:
        reader.close()
    (path,) = section_images([str(svs)], tmp_path / "out").images
    data, _shapes, _ome = full_resolution(path)
    assert data.shape == rgb.shape
    assert np.abs(data.astype(int) - rgb.astype(int)).mean() < 3.0
    assert read_pixel_size_um(path) == pytest.approx(0.499)


def test_a_plain_ome_tiff_is_a_section_image_and_not_converted(tmp_path: Path) -> None:
    """One OME image of plain planes is read as it is."""
    single = tmp_path / "s001.ome.tif"
    write_ome_slide(single, [(80, 90)], ["only"])
    assert not is_slide(single)
    assert section_images([str(single)], tmp_path / "out").images == [str(single)]


def test_label_and_overview_scenes_are_not_sections() -> None:
    """A slide scanner's label, macro and overview images are left out, unless nothing else is
    there."""
    from langslice.core.sections.slides import Scene

    def scene(index: int, name: str) -> Scene:
        return Scene(index, name, (10, 10), ("",), "uint8", None)

    scenes = [scene(0, "label"), scene(1, "overview"), scene(2, "10x_01"), scene(3, "macro image")]
    assert [item.name for item in section_scenes(scenes)] == ["10x_01"]
    assert [item.name for item in section_scenes(scenes[:2])] == ["label", "overview"]


def test_the_pyramid_halves_down_to_the_smallest_edge(tmp_path: Path) -> None:
    """Each level halves the one above, rounding up, until the longer edge is at most the
    smallest edge; a level is the full-resolution scene averaged down, strip by strip."""
    assert level_sizes((1000, 300), SMALL) == [
        (1000, 300),
        (500, 150),
        (250, 75),
        (125, 38),
        (63, 19),
    ]
    slide = tmp_path / "big.ome.tif"
    (plane,) = write_ome_slide(slide, [(300, 410), (20, 20)], ["big", "small"])[:1]
    reader = open_slide(slide)
    try:
        write_scene(reader, reader.scenes[0], tmp_path / "out.ome.tif", pyramid=SMALL)
    finally:
        reader.close()
    with tifffile.TiffFile(tmp_path / "out.ome.tif") as tif:
        levels = [level.asarray() for level in tif.series[0].levels]
    assert [level.shape[1:] for level in levels] == [
        (height, width) for width, height in level_sizes((410, 300), SMALL)
    ]
    assert np.array_equal(levels[0], plane)
    halved = plane[:, :300, :410].reshape(2, 150, 2, 205, 2).mean(axis=(2, 4))
    assert np.abs(levels[1].astype(float) - halved).max() <= 1.0


def test_a_folder_of_slides_and_images_gives_every_section(tmp_path: Path) -> None:
    """A folder's slides are converted beside the job folder and its images kept where they
    are; the converted sections group into a brain by their slide."""
    folder = tmp_path / "mouse1"
    folder.mkdir()
    write_ome_slide(folder / "slideA.ome.tif", [(90, 120), (90, 120)], ["1", "2"])
    Image.fromarray(np.full((50, 60), 90, np.uint8)).save(folder / "extra.png")
    images = folder_images(folder)
    assert sorted(images) == ["extra.png", "slideA_s01.ome.tif", "slideA_s02.ome.tif"]
    job_converted = folder / "langslice" / CONVERTED_DIR
    for name in ("slideA_s01.ome.tif", "slideA_s02.ome.tif"):
        assert Path(images[name]).is_relative_to(job_converted)
    record_files = list(job_converted.glob(f"*/{RECORD_FILE}"))
    assert len(record_files) == 1
    assert json.loads(record_files[0].read_text(encoding="utf-8"))["format"] == 2
    groups = propose_brains([images["slideA_s01.ome.tif"], images["slideA_s02.ome.tif"]])
    assert list(groups) == ["slideA"]


def test_a_folder_without_slides_is_left_to_the_job(tmp_path: Path) -> None:
    """A folder of section images needs no conversion."""
    Image.fromarray(np.zeros((20, 20), np.uint8)).save(tmp_path / "s1.png")
    assert folder_images(tmp_path) == {}
    assert not (tmp_path / "langslice").exists()


def test_a_slide_that_cannot_be_read_is_left_out_with_its_reason(tmp_path: Path) -> None:
    """A broken slide is named with why; the other sources still come through."""
    broken = tmp_path / "broken.czi"
    broken.write_bytes(b"not a czi")
    good = tmp_path / "good.ome.tif"
    write_ome_slide(good, [(60, 70), (60, 70)], ["x", "y"])
    found = section_images([str(broken), str(good)], tmp_path / "out")
    assert len(found.images) == 2
    assert [item.name for item in found.skipped] == [str(broken)]
    assert found.skipped[0].reason


def test_every_door_s_job_of_a_slide_folder_lists_the_converted_sections(tmp_path: Path) -> None:
    """``JobSpec.make``, which the agent CLI, MCP and the library all call, lists a folder's
    slide sections as the job's images; a job folder elsewhere gets them."""
    from langslice.job.settings.spec import JobSpec

    folder = tmp_path / "mouse2"
    folder.mkdir()
    write_ome_slide(folder / "M2.ome.tif", [(80, 100), (80, 100)], ["1", "2"])
    spec = JobSpec.make(folder, job_dir=tmp_path / "elsewhere")
    assert sorted(spec.images) == ["M2_s01.ome.tif", "M2_s02.ome.tif"]
    assert all(
        Path(path).is_relative_to(tmp_path / "elsewhere" / CONVERTED_DIR)
        for path in spec.images.values()
    )


LARGE_SVS = (2400, 3200)


def full_pyramid_working_pages(svs: Path, out: Path) -> list[np.ndarray]:
    """The working pages a full conversion of *svs* gives."""
    reader = open_slide(svs)
    try:
        write_scene(reader, reader.scenes[0], out)
    finally:
        reader.close()
    return read_working_pages(out)[0]


def test_a_large_svs_keeps_a_working_copy_and_reads_full_resolution_from_the_slide(
    tmp_path: Path,
) -> None:
    """A scene longer than twice the working size keeps only its working level down, with the
    pixels a full conversion's working copy has; its full-resolution pixels are the slide's,
    and its full copy, written when a program needs the file, is a full conversion."""
    svs = tmp_path / "slides" / "big.svs"
    svs.parent.mkdir()
    rgb = write_svs(svs, *LARGE_SVS)
    (path,) = section_images([str(svs)], tmp_path / CONVERTED_DIR).images
    assert Path(path).parent.name == WORKING_DIR
    with tifffile.TiffFile(path) as tif:
        width = tif.series[0].shape[1]
    assert width == level_sizes((3200, 2400))[working_level(level_sizes((3200, 2400)))][0]
    expected = full_pyramid_working_pages(svs, tmp_path / "full.ome.tif")
    assert all(
        np.array_equal(a, b) for a, b in zip(read_working_pages(path)[0], expected, strict=True)
    )
    original = original_scene(path)
    assert original is not None and original.size == (3200, 2400)
    assert original.pixel_size_um == pytest.approx(0.499)
    window = read_original(original, (100, 50, 900, 700))
    assert np.array_equal(window.pages[0], rgb[50:700, 100:900])
    assert window.origin == (100, 50) and window.stride == 1 and window.downsample == 1.0
    halved = read_original(original, (0, 0, 3200, 2400), 2)
    assert halved.downsample == 2.0 and halved.pages[0].shape == (1200, 1600, 3)
    copy = full_copy(path)
    assert copy == Path(path).parent.parent / Path(path).name
    with tifffile.TiffFile(copy) as tif:
        assert tif.series[0].shape == rgb.shape
    held = converted_from(path)
    assert held is not None and held.resolution == "working" and converted_from(copy) is not None


def test_a_job_of_a_slide_reads_its_sections_at_the_slide_s_resolution(tmp_path: Path) -> None:
    """A job's section from a working copy has the slide scene's size and pixel size and reads
    its file pixels from the slide; with the slide gone, work on the working copy goes on and a
    full-resolution read is refused, naming the slide."""
    import langslice
    from tests.allen_slab import AllenSlab
    from tests.slab_job import jobs_on

    folder = tmp_path / "brain"
    folder.mkdir()
    rgb = write_svs(folder / "big.svs", *LARGE_SVS)
    with jobs_on(AllenSlab(), tmp_path), langslice.create_job(folder) as job:
        (section,) = job.sections
        assert section.file_size == (3200, 2400)
        assert section.pixel_size_um == pytest.approx(0.499)
        region = section.read_region((10, 20, 500, 400))
        assert np.array_equal(region.pages[0], rgb[20:400, 10:500])
        with pytest.raises(RefusedError, match="3200 x 2400"):
            section.read_region((0, 0, 4000, 10))
    (folder / "big.svs").rename(tmp_path / "moved.svs")
    with jobs_on(AllenSlab(), tmp_path), langslice.open_job(folder) as job:
        (section,) = job.sections
        assert section.file_size == (3200, 2400)
        assert section.image().array.size
        with pytest.raises(RefusedError, match="big.svs"):
            section.read_region((0, 0, 100, 100))


def test_a_folder_converted_by_an_older_langslice_still_reads_its_full_copies(
    tmp_path: Path,
) -> None:
    """A record of format 1 lists full-resolution files: they are read as they are, and no slide
    is opened for them."""
    svs = tmp_path / "old.svs"
    write_svs(svs, *LARGE_SVS)
    folder = tmp_path / "converted" / "old"
    out = folder / "old_s01.ome.tif"
    reader = open_slide(svs)
    try:
        write_scene(reader, reader.scenes[0], out)
    finally:
        reader.close()
    info = svs.stat()
    record = {
        "format": 1,
        "files": {
            out.name: {
                "source": str(svs),
                "scene": 0,
                "scene_name": "old",
                "source_size": info.st_size,
                "source_mtime_ns": info.st_mtime_ns,
            }
        },
        "sources": {},
    }
    (folder / RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    held = converted_from(out)
    assert held is not None and held.resolution == "full"
    assert original_scene(out) is None
    assert full_copy(out) == out
