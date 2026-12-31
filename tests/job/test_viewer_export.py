"""The run viewer's zip: every section's image as a deep-zoom pyramid in display pixels and its
atlas region borders as rings in the same pixels, the layers the page switches between, and
the entries as the page reads them."""

from __future__ import annotations

import json
import math
import tempfile
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile
from PIL import Image

from langslice.core.atlas.ontology import ontology_of
from langslice.core.sections.native import windowed
from langslice.job.exports.viewer_borders import detail_levels, mask_rings, ring_points
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS, jobs_on, slab_job, write_sections

ENLARGE = 4
TILE = 512
OVERLAP = 1
RUN_KEYS = {
    "format",
    "version",
    "title",
    "created",
    "langslice",
    "atlas",
    "plane",
    "tile",
    "image",
    "levels",
    "layers",
    "regions",
    "sections",
}
SECTION_KEYS = {
    "key",
    "id",
    "file",
    "size",
    "levels",
    "um_per_px",
    "position_mm",
    "pitch_deg",
    "yaw_deg",
    "rotation_deg",
    "flip",
    "stage",
    "layers",
    "damage",
    "channel_limits",
}
TURNED = {
    "s0.png": {"rotation_deg": 0, "flip": False},
    "s1.png": {"rotation_deg": 90, "flip": False},
}
FLIPPED = {"s2.png": {"rotation_deg": 0, "flip": True}}


def enlarged(folder: Path) -> None:
    """The slab's sections, each four times as large."""
    write_sections(folder)
    for path in folder.glob("*.png"):
        image = Image.open(path)
        image.resize(
            (image.width * ENLARGE, image.height * ENLARGE), Image.Resampling.BICUBIC
        ).save(path)


def two_channel_tiffs(folder: Path) -> None:
    """The slab's sections as tiled 16-bit TIFFs of two channels (the grey and its inverse)."""
    write_sections(folder)
    for path in sorted(folder.glob("*.png")):
        grey = np.asarray(Image.open(path))[..., 0].astype(np.uint16) * 200
        planes = np.stack([grey, (255 * 200 - grey).astype(np.uint16)])
        tifffile.imwrite(path.with_suffix(".tif"), planes, tile=(64, 64), photometric="minisblack")
        path.unlink()


@contextmanager
def job_of(write: Callable[[Path], None], **kwargs: Any) -> Iterator[Any]:
    """A job on the slab's sections as *write* draws them, on the slab atlas."""
    import langslice

    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root,
        jobs_on(AllenSlab(), root),
    ):
        folder = Path(root) / "stack"
        write(folder)
        kwargs.setdefault("tasks", ["position", "transform", "nonlinear"])
        with langslice.create_job(folder, **kwargs) as job:
            yield job


def image_of(job: Any, section: str) -> Path:
    """The image file of *section*, beside the job folder."""
    return Path(job.folder).parent / section


def level_count(size: tuple[int, int]) -> int:
    count = 1
    while max(math.ceil(size[0] / 2 ** (count - 1)), math.ceil(size[1] / 2 ** (count - 1))) > TILE:
        count += 1
    return count


def tile_extent(length: int, index: int) -> int:
    start = index * TILE - (OVERLAP if index else 0)
    return min((index + 1) * TILE + OVERLAP, length) - start


def read_zip(path: str) -> tuple[zipfile.ZipFile, dict[str, Any]]:
    archive = zipfile.ZipFile(path)
    return archive, json.loads(archive.read("run.json"))


def decoded(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_UNCHANGED)


def even_odd(rings: list[list[float]], size: tuple[int, int]) -> np.ndarray:
    """The pixels whose centres lie inside *rings*, filled even-odd."""
    filled = np.zeros((size[1], size[0]), dtype=np.uint8)
    for ring in rings:
        one = np.zeros_like(filled)
        points = np.asarray(ring).reshape(-1, 2) - 0.5
        cv2.fillPoly(one, [np.round(points * 16).astype(np.int32)], 1, shift=4)
        filled ^= one
    return filled.astype(bool)


def shown(labels: np.ndarray, rotation_deg: int, flip: bool) -> np.ndarray:
    """A file-oriented array as LangSlice shows the section: a counter-clockwise quarter turn
    per 90 degrees (PIL's), then a left-right flip."""
    turned = np.rot90(labels, rotation_deg // 90)
    return np.fliplr(turned) if flip else turned


def test_the_zip_holds_each_section_s_pyramid_and_borders_in_display_pixels() -> None:
    """Tiles cover each level as the level math says, with their overlap; borders lie on the
    image, neighbouring regions share their points, and a turned or flipped section's rings
    cover the same pixels as LangSlice's label map shown the same way."""
    orientation = {**TURNED, **FLIPPED}
    with job_of(
        enlarged,
        positions=POSITIONS,
        pixel_size_um=PIXEL_SIZE_UM / ENLARGE,
        orientation=orientation,
    ) as job:
        written = job.export("viewer")
        archive, run = read_zip(written.path)
        assert Path(written.path).name == "stack.zip"
        for info in archive.infolist():
            assert info.filename.isascii()
            jpeg = info.filename.endswith(".jpg")
            assert info.compress_type == (zipfile.ZIP_STORED if jpeg else zipfile.ZIP_DEFLATED)
        assert set(run) == RUN_KEYS
        assert run["format"] == "langslice-viewer" and run["version"] == 2
        assert run["tile"] == {"size": TILE, "overlap": OVERLAP, "format": "jpg"}
        assert run["image"]["mode"] == "channels"
        assert [channel["name"] for channel in run["image"]["channels"]] == ["gray"]
        assert run["levels"][-1] == {"key": "leaf", "label": "All regions", "depth": None}
        assert 2 <= len(run["levels"]) <= 6
        assert [layer["key"] for layer in run["layers"]] == ["final"]
        ontology = ontology_of(AllenSlab())
        regions = {int(sid): entry for sid, entry in run["regions"].items()}
        for sid in regions:
            assert all(up in regions for up in ontology.ancestors(sid))
            assert regions[sid][3] == ontology.parent.get(sid, 0)
        assert [entry["key"] for entry in run["sections"]] == ["000", "001", "002"]
        for entry in run["sections"]:
            assert set(entry) == SECTION_KEYS
            file_w, file_h = Image.open(image_of(job, entry["id"])).size
            turn = orientation[entry["id"]]
            size = (file_h, file_w) if turn["rotation_deg"] % 180 else (file_w, file_h)
            assert tuple(entry["size"]) == size
            assert entry["um_per_px"] == PIXEL_SIZE_UM / ENLARGE
            assert entry["levels"] == level_count(size) == 3
            assert entry["stage"] == "positioned" and entry["layers"] == ["final"]
            key = entry["key"]
            for level in range(entry["levels"]):
                width = math.ceil(size[0] / 2**level)
                height = math.ceil(size[1] / 2**level)
                cols, rows = math.ceil(width / TILE), math.ceil(height / TILE)
                names = {
                    name
                    for name in archive.namelist()
                    if name.startswith(f"sections/{key}/tiles/{level}/")
                }
                assert len(names) == cols * rows
                for col in range(cols):
                    for row in range(rows):
                        tile = decoded(archive, f"sections/{key}/tiles/{level}/{col}_{row}_0.jpg")
                        assert tile.shape == (tile_extent(height, row), tile_extent(width, col))
            assert max(decoded(archive, f"sections/{key}/thumb.jpg").shape[:2]) == 384
            borders = json.loads(archive.read(f"sections/{key}/borders.json"))
            assert list(borders["layers"]) == ["final"] and borders["left"]["final"]
            assert len(borders["layers"]["final"]) == len(run["levels"])
            unit = borders["unit"]
            for level_regions in borders["layers"]["final"]:
                for sid, stored in level_regions:
                    assert str(sid) in run["regions"]
                    for ring in stored:
                        assert all(isinstance(step, int) for step in ring)
                        points = ring_points(ring, unit)
                        assert len(ring) % 2 == 0 and len(points) >= 3
                        assert points.min() >= 0
                        assert (points[:, 0] <= size[0]).all() and (points[:, 1] <= size[1]).all()
            leaf = [
                (sid, [ring_points(ring, unit).ravel().tolist() for ring in stored])
                for sid, stored in borders["layers"]["final"][-1]
            ]
            points = {
                sid: {tuple(p) for ring in rings for p in np.asarray(ring).reshape(-1, 2).tolist()}
                for sid, rings in leaf
            }
            shared = max(len(points[a] & points[b]) for a in points for b in points if a < b)
            assert shared >= 20
            maps = job.section_maps(entry["id"], full_resolution=True)
            labels = shown(maps.labels, turn["rotation_deg"], turn["flip"])
            assert labels.shape == (size[1], size[0])
            overlaps: list[float] = []
            for sid, rings in leaf:
                truth = labels == sid
                if truth.sum() < 4000:
                    continue
                drawn = even_odd(rings, size)
                overlaps.append((drawn & truth).sum() / float((drawn | truth).sum()))
                assert overlaps[-1] > 0.7, (entry["id"], sid, overlaps[-1])
            assert len(overlaps) >= 3 and np.mean(overlaps) > 0.9


def test_level_zero_tiles_are_the_file_s_own_pixels_shown_as_langslice_shows_them() -> None:
    """A turned section's first tile holds the file's pixels turned, at full resolution."""
    with job_of(
        enlarged, positions=POSITIONS, pixel_size_um=PIXEL_SIZE_UM / ENLARGE, orientation=TURNED
    ) as job:
        archive, run = read_zip(job.export("viewer", sections=["s1.png"]).path)
        (entry,) = run["sections"]
        grey = np.asarray(Image.open(image_of(job, "s1.png")))[..., 0]
        expected = shown(grey, 90, False)
        tile = decoded(archive, "sections/000/tiles/0/0_0_0.jpg").astype(np.float32)
        rows, cols = tile.shape
        assert np.abs(tile - expected[:rows, :cols]).mean() < 2.0
        assert tuple(entry["size"]) == (grey.shape[0], grey.shape[1])


def test_a_warp_adds_the_linear_layer_and_another_job_a_layer_of_its_own() -> None:
    """A warped section has borders with and without its warp; a job of the same images given
    in compare adds its own borders, labelled with its name."""
    with slab_job(positions=POSITIONS) as job:
        import langslice

        section = "s1.png"
        identity = job.section(section).fixed_space(size=32).registration(affine=np.eye(3))
        assert job.write([identity]).ok
        space = job.section(section).fixed_space(size=128)
        field = np.zeros((*space.shape, 2))
        field[..., 0] = 6.0
        assert job.write([space.registration(displacement_field=field)]).ok
        images = Path(job.folder).parent
        other_folder = images.parent / "other"
        moved = {name: position + 0.3 for name, position in POSITIONS.items()}
        with langslice.create_job(
            images,
            job_dir=other_folder,
            tasks=["position", "transform", "nonlinear"],
            pixel_size_um=PIXEL_SIZE_UM,
            positions=moved,
        ):
            pass
        written = job.export("viewer", compare=[str(other_folder)])
        archive, run = read_zip(written.path)
        assert run["layers"] == [
            {"key": "final", "label": run["title"]},
            {"key": "linear", "label": f"{run['title']}, before warp"},
            {"key": "j1", "label": "other"},
        ]
        stages = {entry["id"]: entry for entry in run["sections"]}
        assert stages[section]["stage"] == "warped"
        assert stages[section]["layers"] == ["final", "linear", "j1"]
        assert stages["s0.png"]["layers"] == ["final", "j1"]
        borders = json.loads(archive.read(f"sections/{stages[section]['key']}/borders.json"))
        assert list(borders["left"]) == ["final", "linear", "j1"]
        finest = {key: levels[-1] for key, levels in borders["layers"].items()}
        assert finest["final"] != finest["linear"] and finest["final"] != finest["j1"]


def test_many_channels_are_read_window_by_window_and_capped_in_pixel_size() -> None:
    """Tiled 16-bit TIFFs of two channels are channels mode, one greyscale tile per channel,
    each channel's file intensities stretched as its working plane; finest_um halves them."""
    positions = {Path(name).with_suffix(".tif").name: mm for name, mm in POSITIONS.items()}
    with job_of(two_channel_tiffs, positions=positions, pixel_size_um=PIXEL_SIZE_UM) as job:
        path = image_of(job, "s0.tif")
        assert windowed(path)
        archive, run = read_zip(job.export("viewer", finest_um=2 * PIXEL_SIZE_UM).path)
        channels = run["image"]["channels"]
        assert [channel["name"] for channel in channels] == ["ch1", "ch2"]
        assert all(len(channel["color"]) == 3 for channel in channels)
        entry = run["sections"][0]
        file_h, file_w = tifffile.imread(path).shape[1:]
        assert tuple(entry["size"]) == (math.ceil(file_w / 2), math.ceil(file_h / 2))
        assert entry["um_per_px"] == 2 * PIXEL_SIZE_UM
        assert len(entry["channel_limits"]) == 2
        planes = tifffile.imread(path).astype(np.float32)
        for channel in range(2):
            stretched = (planes[channel] - planes[channel].min()) / np.ptp(planes[channel]) * 255
            halved = cv2.resize(stretched, (file_w // 2, file_h // 2), interpolation=cv2.INTER_AREA)
            tile = decoded(archive, f"sections/000/tiles/0/0_0_{channel}.jpg").astype(np.float32)
            rows, cols = min(tile.shape[0], halved.shape[0]), min(tile.shape[1], halved.shape[1])
            assert np.abs(tile[:rows, :cols] - halved[:rows, :cols]).mean() < 2.0


def test_the_detail_levels_end_with_every_region_and_differ_from_each_other() -> None:
    levels = detail_levels(ontology_of(AllenSlab()))
    assert levels[-1].depth is None and len(levels) <= 6
    depths = [level.depth for level in levels[:-1]]
    assert depths == sorted(depths) and len(set(depths)) == len(depths)


def corners(ring: list[int]) -> list[tuple[float, float]]:
    """A stored ring's points, sorted, in display pixels."""
    return sorted((float(x), float(y)) for x, y in ring_points(ring, 0.25))


def test_a_region_s_line_runs_through_the_midpoints_and_its_pixels_touch_only_by_edges() -> None:
    """A block of pixels is the ring through its edges' midpoints, its corners cut, and two
    blocks touching only at a corner are two rings."""
    block = [(4.5, 3.0), (4.5, 4.0), (5.0, 2.5), (5.0, 4.5), (6.0, 2.5), (6.0, 4.5), (6.5, 3.0)]
    block.append((6.5, 4.0))
    (ring,) = mask_rings(np.ones((2, 2), dtype=bool), (3, 5), np.eye(3))
    assert corners(ring) == block
    corner = np.kron(np.eye(2, dtype=bool), np.ones((2, 2), dtype=bool))
    traced = sorted(corners(ring) for ring in mask_rings(corner, (3, 5), np.eye(3)))
    assert traced == [block, sorted((x + 2.0, y + 2.0) for x, y in block)]
