"""Slides are converted when images are added: each scene becomes a pyramidal OME-TIFF with its
pixel size and the original is never touched. A slide whose reader reads a window at a time
keeps a working copy and reads full resolution from the slide; the others keep a full copy. The
readers of the other formats are checked on real files by ``tests/real/test_slide_files.py``."""

from __future__ import annotations

import json
import struct
import zlib
from itertools import starmap
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import tifffile
from PIL import Image

import langslice
from langslice.core.refusal import RefusedError
from langslice.core.sections.native import read_original
from langslice.core.sections.reading import read_pixel_size_um, working_copy
from langslice.core.sections.slides import (
    Pyramid,
    Scene,
    close_held_slides,
    is_slide,
    level_sizes,
    open_slide,
    section_scenes,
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
    original_scene,
    section_images,
)
from langslice.job.project import propose_brains
from langslice.job.settings.spec import JobSpec
from tests.allen_slab import AllenSlab
from tests.slab_job import jobs_on

PIXEL_UM = 0.65
SMALL = Pyramid(tile_px=64, smallest_edge_px=64, strip_rows=96)
LARGE_SVS = (2400, 3200)


def tissue(height: int, width: int, seed: int) -> np.ndarray:
    """A 16-bit plane: a bright ellipse on a dim, noisy background."""
    rows, cols = np.mgrid[0:height, 0:width]
    inside = ((rows - height / 2) / (height / 2.6)) ** 2 + ((cols - width / 2) / (width / 2.4)) ** 2
    noise = np.random.default_rng(seed).integers(0, 200, size=(height, width))
    return (np.where(inside < 1, 30000, 800) + noise).astype(np.uint16)


def write_ome_slide(path: Path, sizes: list[tuple[int, int]], names: list[str]) -> list[np.ndarray]:
    """A multi-scene OME-TIFF of two-channel planes, one scene per size."""
    planes: list[np.ndarray] = []
    with tifffile.TiffWriter(path, ome=True) as tif:
        for index, ((height, width), name) in enumerate(zip(sizes, names, strict=True)):
            planes.append(
                np.stack([tissue(height, width, index), tissue(height, width, index + 9)])
            )
            channels = {"Name": ["DAPI", "FITC"]}
            size = {"PhysicalSizeX": PIXEL_UM, "PhysicalSizeY": PIXEL_UM}
            tif.write(
                planes[-1], metadata={"axes": "CYX", "Name": name, "Channel": channels, **size}
            )
    return planes


def write_svs(path: Path, height: int, width: int) -> np.ndarray:
    """An Aperio SVS: a tiled RGB TIFF whose description gives the microns per pixel."""
    rows, cols = np.mgrid[0:height, 0:width]
    rgb = np.stack([rows * 255 // height, cols * 255 // width, np.full_like(rows, 128)], axis=-1)
    rgb = rgb.astype(np.uint8)
    description = (
        f"Aperio Image Library v12.0.0\r\n{width}x{height} [0,0 {width}x{height}] (64x64) "
        "RAW|AppMag = 20|MPP = 0.4990"
    )
    tifffile.imwrite(path, rgb, tile=(64, 64), photometric="rgb", description=description)
    return rgb


ND2_MAGIC = 0x0ABECEDA
ND2_FRAME_NAME_BYTES = 4072
"""A frame chunk's name field: its pixels start 4096 bytes into the chunk, after a timestamp."""
Nd2Value = dict[str, "Nd2Value"] | bool | int | float | str


def _clx_item(name: str, value: Nd2Value) -> bytes:
    """One item of ND2's CLX lite metadata: a level of items for a dict, else a value."""
    head = (name + "\0").encode("utf-16-le")
    head = bytes([len(name) + 1]) + head
    match value:
        case dict():
            items = list(starmap(_clx_item, value.items()))
            body = b"".join(items)
            size = 1 + len(head) + 12 + len(body)
            counts = struct.pack("<IQ", len(items), size)
            return bytes([11]) + head + counts + body + bytes(8 * len(items))
        case bool():
            return bytes([1]) + head + struct.pack("<B", value)
        case int():
            return bytes([3]) + head + struct.pack("<I", value)
        case float():
            return bytes([6]) + head + struct.pack("<d", value)
        case str():
            return bytes([8]) + head + (value + "\0").encode("utf-16-le")


def write_nd2(path: Path, frame: np.ndarray, *, compressed: bool = False) -> None:
    """A one-frame ND2 of file version 3.0: *frame* ``(rows, cols, channels)`` 16-bit, named
    DAPI, FITC, ..., at :data:`PIXEL_UM`, stored as it is or zlib-compressed."""
    height, width, count = frame.shape
    attributes: Nd2Value = {
        "uiWidth": width,
        "uiWidthBytes": width * count * 2,
        "uiHeight": height,
        "uiComp": count,
        "uiBpcInMemory": 16,
        "uiBpcSignificant": 16,
        "uiSequenceCount": 1,
        "eCompression": 0 if compressed else 2,
    }
    spectrum: Nd2Value = {"uiCount": 0}
    probe: Nd2Value = {"m_ExcitationSpectrum": spectrum, "m_EmissionSpectrum": spectrum}
    names = ["DAPI", "FITC", "TRITC"][:count]
    planes: Nd2Value = {
        f"a{index}": {"sDescription": name, "pFluorescentProbe": probe}
        for index, name in enumerate(names)
    }
    metadata: Nd2Value = {
        "bCalibrated": True,
        "dCalibration": PIXEL_UM,
        "sPicturePlanes": {"uiCount": count, "sPlaneNew": planes},
    }
    pixels = np.ascontiguousarray(frame, dtype=np.uint16).tobytes()
    chunks = [
        (b"ImageDataSeq|0!", bytes(8) + (zlib.compress(pixels) if compressed else pixels)),
        (b"ImageAttributesLV!", _clx_item("SLxImageAttributes", attributes)),
        (b"ImageMetadataSeqLV|0!", _clx_item("SLxPictureMetadata", metadata)),
        (b"CustomData|AcqTimesCache!", struct.pack("<d", 0.0)),
    ]
    out = bytearray(struct.pack("<IIQ", ND2_MAGIC, 32, 64) + b"ND2 FILE SIGNATURE CHUNK NAME01!")
    out += b"Ver3.0".ljust(64, b"\0")
    listed = b""
    for name, data in chunks:
        out += bytes(-len(out) % 4096)
        name_bytes = ND2_FRAME_NAME_BYTES if name.startswith(b"ImageDataSeq") else 32
        listed += name + struct.pack("<QQ", len(out), len(data))
        out += struct.pack("<IIQ", ND2_MAGIC, name_bytes, len(data))
        out += name.ljust(name_bytes, b"\0") + data
    out += bytes(-len(out) % 4096)
    listed += b"ND2 CHUNK MAP SIGNATURE 0000001!" + struct.pack("<Q", len(out))
    out += struct.pack("<IIQ", ND2_MAGIC, 32, len(listed)) + b"ND2 FILEMAP SIGNATURE NAME 0001!"
    path.write_bytes(bytes(out + listed))


def full_resolution(path: str | Path) -> tuple[np.ndarray, tuple[int, ...], str, str]:
    """A converted file's full-resolution pixels, its first level's shape, OME name and channels."""
    with tifffile.TiffFile(path) as tif:
        level = tif.series[0].levels[0]
        data, shape, ome = level.asarray(), tuple(level.shape), tif.ome_metadata
    image = ElementTree.fromstring(ome or "").find("{*}Image")
    assert image is not None
    channels = ",".join(item.get("Name", "") for item in image.findall(".//{*}Channel"))
    return data, shape, image.get("Name", ""), channels


def test_each_scene_of_a_slide_becomes_a_section_reused_until_the_slide_changes(
    tmp_path: Path,
) -> None:
    """Each scene of a two-scene OME-TIFF is its own file at full resolution with its name,
    channels and pixel size; the slide is untouched, adding it again writes nothing and a slide
    written again is converted again. One OME image of plain planes is not converted."""
    slide = tmp_path / "Brain1_slide.ome.tif"
    planes = write_ome_slide(slide, [(300, 420), (180, 250)], ["Region A", "Region B"])
    before = slide.read_bytes()
    assert is_slide(slide)
    found = section_images([str(slide)], tmp_path / CONVERTED_DIR)
    assert [Path(path).name for path in found.images] == [
        "Brain1_slide_s01.ome.tif",
        "Brain1_slide_s02.ome.tif",
    ]
    for path, plane, name in zip(found.images, planes, ["Region A", "Region B"], strict=True):
        data, shape, ome_name, channels = full_resolution(path)
        assert np.array_equal(data, plane) and shape == plane.shape
        assert (ome_name, channels) == (name, "DAPI,FITC")
        assert read_pixel_size_um(path) == pytest.approx(PIXEL_UM)
        held = converted_from(path)
        assert held is not None and Path(held.source) == slide
    assert slide.read_bytes() == before
    stamps = [Path(path).stat().st_mtime_ns for path in found.images]
    again = section_images([str(slide)], tmp_path / CONVERTED_DIR).images
    assert again == found.images and [Path(path).stat().st_mtime_ns for path in again] == stamps
    write_ome_slide(slide, [(130, 170), (100, 140)], ["a", "b"])
    changed = section_images([str(slide)], tmp_path / CONVERTED_DIR).images
    assert full_resolution(changed[0])[0].shape == (2, 130, 170)
    single = tmp_path / "s001.ome.tif"
    write_ome_slide(single, [(80, 90)], ["only"])
    assert not is_slide(single)
    assert section_images([str(single)], tmp_path / "out").images == [str(single)]


def test_label_and_overview_scenes_are_not_sections() -> None:
    """A scanner's label, macro and overview images are left out, unless nothing else is there."""
    scenes = [
        Scene(index, name, (10, 10), ("",), "uint8", None)
        for index, name in enumerate(["label", "overview", "10x_01", "macro image"])
    ]
    assert [item.name for item in section_scenes(scenes)] == ["10x_01"]
    assert [item.name for item in section_scenes(scenes[:2])] == ["label", "overview"]


def test_the_pyramid_halves_down_to_the_smallest_edge(tmp_path: Path) -> None:
    """Each level halves the one above, rounding up, until the longer edge is at most the
    smallest edge; a level is the full-resolution scene averaged down, strip by strip."""
    sizes = level_sizes((410, 300), SMALL)
    assert sizes == [(410, 300), (205, 150), (103, 75), (52, 38)]
    slide = tmp_path / "big.ome.tif"
    plane = write_ome_slide(slide, [(300, 410), (20, 20)], ["big", "small"])[0]
    reader = open_slide(slide)
    try:
        write_scene(reader, reader.scenes[0], tmp_path / "out.ome.tif", pyramid=SMALL)
    finally:
        reader.close()
    with tifffile.TiffFile(tmp_path / "out.ome.tif") as tif:
        levels = [level.asarray() for level in tif.series[0].levels]
    assert [level.shape[1:] for level in levels] == [(height, width) for width, height in sizes]
    assert np.array_equal(levels[0], plane)
    halved = plane.reshape(2, 150, 2, 205, 2).mean(axis=(2, 4))
    assert np.abs(levels[1].astype(float) - halved).max() <= 1.0


def test_a_folder_of_slides_and_images_gives_every_section(tmp_path: Path) -> None:
    """A folder's slides are converted beside its job folder (or a job folder elsewhere) and its
    images kept where they are; the sections group into a brain by their slide. A broken slide
    is left out with why, and a folder of plain images needs no conversion."""
    folder = tmp_path / "mouse1"
    folder.mkdir()
    write_ome_slide(folder / "slideA.ome.tif", [(90, 120), (90, 120)], ["1", "2"])
    Image.fromarray(np.full((50, 60), 90, np.uint8)).save(folder / "extra.png")
    images = folder_images(folder)
    slides = ["slideA_s01.ome.tif", "slideA_s02.ome.tif"]
    assert sorted(images) == ["extra.png", *slides]
    converted = folder / "langslice" / CONVERTED_DIR
    assert all(Path(images[name]).is_relative_to(converted) for name in slides)
    (record,) = converted.glob(f"*/{RECORD_FILE}")
    assert json.loads(record.read_text(encoding="utf-8"))["format"] == 2
    assert list(propose_brains([images[name] for name in slides])) == ["slideA"]
    spec = JobSpec.make(folder, job_dir=tmp_path / "elsewhere")
    elsewhere = tmp_path / "elsewhere" / CONVERTED_DIR
    assert all(Path(spec.images[name]).is_relative_to(elsewhere) for name in slides)
    broken = tmp_path / "broken.czi"
    broken.write_bytes(b"not a czi")
    found = section_images([str(broken), str(folder / "slideA.ome.tif")], tmp_path / "out")
    assert len(found.images) == 2 and [item.name for item in found.skipped] == [str(broken)]
    assert found.skipped[0].reason
    plain = tmp_path / "plain"
    plain.mkdir()
    Image.fromarray(np.zeros((20, 20), np.uint8)).save(plain / "s1.png")
    assert folder_images(plain) == {} and not (plain / "langslice").exists()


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
    sizes = level_sizes((3200, 2400))
    assert full_resolution(path)[1][1] == sizes[working_level(sizes)][0]
    reader = open_slide(svs)
    try:
        assert reader.scenes[0].rgb
        write_scene(reader, reader.scenes[0], tmp_path / "full.ome.tif")
    finally:
        reader.close()
    expected = working_copy(tmp_path / "full.ome.tif").planes
    kept = working_copy(path).planes
    assert all(starmap(np.array_equal, zip(kept, expected, strict=True)))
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
    assert np.abs(full_resolution(copy)[0].astype(int) - rgb.astype(int)).mean() < 3.0
    assert read_pixel_size_um(copy) == pytest.approx(0.499)
    held = converted_from(path)
    assert held is not None and held.resolution == "working" and converted_from(copy) is not None


def test_a_large_ome_tiff_scene_keeps_a_working_copy_read_from_the_slide(tmp_path: Path) -> None:
    """A multi-image OME-TIFF's large scene keeps a working copy whose full-resolution windows
    are the slide's own pixels, and its full copy is a full conversion; a small scene is
    written as a full copy. A slide moved away is refused, naming it."""
    slides = tmp_path / "slides"
    slides.mkdir()
    planes = write_ome_slide(slides / "wide.ome.tif", [(200, 3200), (120, 150)], ["wide", "small"])
    found = section_images([str(slides)], tmp_path / CONVERTED_DIR).images
    assert [Path(path).parent.name == WORKING_DIR for path in found] == [True, False]
    wide = original_scene(found[0])
    assert wide is not None and wide.size == (3200, 200)
    window = read_original(wide, (2900, 20, 3150, 180))
    assert all(
        starmap(np.array_equal, zip(window.pages, planes[0][:, 20:180, 2900:3150], strict=True))
    )
    assert np.array_equal(full_resolution(full_copy(found[0]))[0], planes[0])
    close_held_slides()
    (slides / "wide.ome.tif").rename(tmp_path / "moved.ome.tif")
    with pytest.raises(RefusedError, match="wide.ome.tif"):
        read_original(wide, (0, 0, 10, 10))


def test_an_uncompressed_nd2_keeps_a_working_copy_a_compressed_one_a_full_copy(
    tmp_path: Path,
) -> None:
    """An uncompressed ND2's large scene keeps a working copy whose full-resolution windows are
    sliced from the frame nd2 memory-maps; a compressed ND2, decoded a whole frame for each
    window, is written as a full copy. A slide moved away is refused, naming it."""
    slides = tmp_path / "slides"
    slides.mkdir()
    frame = np.stack([tissue(240, 3300, 1), tissue(240, 3300, 2)], axis=-1)
    write_nd2(slides / "plain.nd2", frame)
    write_nd2(slides / "packed.nd2", frame, compressed=True)
    found = section_images([str(slides)], tmp_path / CONVERTED_DIR).images
    assert [Path(path).name for path in found] == ["packed_s01.ome.tif", "plain_s01.ome.tif"]
    assert [Path(path).parent.name == WORKING_DIR for path in found] == [False, True]
    assert np.array_equal(full_resolution(found[0])[0], frame.transpose(2, 0, 1))
    plain = original_scene(found[1])
    assert plain is not None and plain.size == (3300, 240)
    assert plain.pixel_size_um == pytest.approx(PIXEL_UM)
    window = read_original(plain, (3000, 10, 3290, 230))
    assert np.array_equal(np.stack(window.pages, axis=-1), frame[10:230, 3000:3290])
    assert np.array_equal(full_resolution(full_copy(found[1]))[0], frame.transpose(2, 0, 1))
    close_held_slides()
    (slides / "plain.nd2").rename(tmp_path / "moved.nd2")
    with pytest.raises(RefusedError, match="plain.nd2"):
        read_original(plain, (0, 0, 10, 10))


def test_a_job_of_a_slide_reads_its_sections_at_the_slide_s_resolution(tmp_path: Path) -> None:
    """A job's section from a working copy has the slide scene's size and pixel size and reads
    its file pixels from the slide; with the slide gone, work on the working copy goes on and a
    full-resolution read is refused, naming the slide."""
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
        assert section.file_size == (3200, 2400) and section.image().array.size
        with pytest.raises(RefusedError, match="big.svs"):
            section.read_region((0, 0, 100, 100))


def test_a_folder_converted_by_an_older_langslice_still_reads_its_full_copies(
    tmp_path: Path,
) -> None:
    """A record of format 1 lists full-resolution files, read as they are with no slide opened."""
    svs = tmp_path / "old.svs"
    write_svs(svs, *LARGE_SVS)
    out = tmp_path / "converted" / "old" / "old_s01.ome.tif"
    reader = open_slide(svs)
    try:
        write_scene(reader, reader.scenes[0], out)
    finally:
        reader.close()
    info = svs.stat()
    source = {"source": str(svs), "scene": 0, "scene_name": "old", "source_size": info.st_size}
    files = {out.name: {**source, "source_mtime_ns": info.st_mtime_ns}}
    record = {"format": 1, "files": files, "sources": {}}
    (out.parent / RECORD_FILE).write_text(json.dumps(record), encoding="utf-8")
    held = converted_from(out)
    assert held is not None and held.resolution == "full"
    assert original_scene(out) is None and full_copy(out) == out
