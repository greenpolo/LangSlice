"""The run viewer's zip: every section's image as a deep-zoom pyramid in display pixels and its
atlas region borders as rings in the same pixels, and the layers the page switches between."""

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

import langslice
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM, POSITIONS, jobs_on, slab_job, write_sections

ENLARGE = 4
TILE = 512
ORIENTATION = {
    "s0.png": {"rotation_deg": 0, "flip": False},
    "s1.png": {"rotation_deg": 90, "flip": False},
    "s2.png": {"rotation_deg": 0, "flip": True},
}


def enlarged(folder: Path) -> None:
    """The slab's sections, each four times as large."""
    write_sections(folder)
    for path in folder.glob("*.png"):
        image = Image.open(path)
        size = (image.width * ENLARGE, image.height * ENLARGE)
        image.resize(size, Image.Resampling.BICUBIC).save(path)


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
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root,
        jobs_on(AllenSlab(), root),
    ):
        write(Path(root) / "stack")
        with langslice.create_job(Path(root) / "stack", tasks=["position"], **kwargs) as job:
            yield job


def read_zip(path: str) -> tuple[zipfile.ZipFile, dict[str, Any]]:
    archive = zipfile.ZipFile(path)
    return archive, json.loads(archive.read("run.json"))


def decoded(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_UNCHANGED)


def shown(array: np.ndarray, rotation_deg: int, flip: bool) -> np.ndarray:
    """A file-oriented array as LangSlice shows the section."""
    turned = np.rot90(array, rotation_deg // 90)
    return np.fliplr(turned) if flip else turned


def filled(rings: list[np.ndarray], size: tuple[int, int]) -> np.ndarray:
    """The pixels whose centres lie inside *rings*, filled even-odd."""
    inside = np.zeros((size[1], size[0]), dtype=np.uint8)
    for ring in rings:
        one = np.zeros_like(inside)
        cv2.fillPoly(one, [np.round((ring - 0.5) * 16).astype(np.int32)], 1, shift=4)
        inside ^= one
    return inside.astype(bool)


def test_the_zip_holds_each_section_s_own_pixels_and_borders_in_display_pixels() -> None:
    with job_of(
        enlarged,
        positions=POSITIONS,
        pixel_size_um=PIXEL_SIZE_UM / ENLARGE,
        orientation=ORIENTATION,
    ) as job:
        written = job.export("viewer")
        archive, run = read_zip(written.path)
        assert Path(written.path).name == "stack.zip"
        for entry in run["sections"]:
            turn = ORIENTATION[entry["id"]]
            image = np.asarray(Image.open(Path(job.folder).parent / entry["id"]))[..., 0]
            grey = shown(image, **turn)
            size = (grey.shape[1], grey.shape[0])
            assert tuple(entry["size"]) == size and entry["um_per_px"] == PIXEL_SIZE_UM / ENLARGE
            assert entry["levels"] == 1 + math.ceil(math.log2(max(size) / TILE)) == 3
            key = entry["key"]
            tile = decoded(archive, f"sections/{key}/tiles/0/0_0_0.jpg").astype(np.float32)
            assert np.abs(tile - grey[: tile.shape[0], : tile.shape[1]]).mean() < 2.0
            borders = json.loads(archive.read(f"sections/{key}/borders.json"))
            assert len(borders["layers"]["final"]) == len(run["levels"])
            leaf = {
                sid: [
                    np.cumsum(np.asarray(ring).reshape(-1, 2), axis=0) * borders["unit"]
                    for ring in rings
                ]
                for sid, rings in borders["layers"]["final"][-1]
            }
            assert all(
                ((ring >= 0) & (ring <= size)).all() for rings in leaf.values() for ring in rings
            )
            labels = shown(job.section_maps(entry["id"], full_resolution=True).labels, **turn)
            overlaps = [
                (filled(rings, size) & (labels == sid)).sum()
                / float((filled(rings, size) | (labels == sid)).sum())
                for sid, rings in leaf.items()
                if (labels == sid).sum() >= 4000
            ]
            assert len(overlaps) >= 3 and min(overlaps) > 0.7 and np.mean(overlaps) > 0.9


def test_a_warp_adds_the_linear_layer_and_another_job_a_layer_of_its_own() -> None:
    with slab_job(positions=POSITIONS) as job:
        section = "s1.png"
        placed = job.section(section)
        assert job.write([placed.transform_from(placed.fixed_to_moving)]).ok
        shifted = job.section(section).native_xy(warp="linear") + np.array([6.0, 0.0])
        assert job.write([job.section(section).deformation_from(shifted)]).ok
        images = Path(job.folder).parent
        other = images.parent / "other"
        moved = {name: position + 0.3 for name, position in POSITIONS.items()}
        with langslice.create_job(
            images, job_dir=other, tasks=["position"], pixel_size_um=PIXEL_SIZE_UM, positions=moved
        ):
            pass
        archive, run = read_zip(job.export("viewer", compare=[str(other)]).path)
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


def test_each_channel_of_a_many_channel_image_is_its_own_stretched_tile() -> None:
    positions = {Path(name).with_suffix(".tif").name: mm for name, mm in POSITIONS.items()}
    with job_of(two_channel_tiffs, positions=positions, pixel_size_um=PIXEL_SIZE_UM) as job:
        path = Path(job.folder).parent / "s0.tif"
        archive, run = read_zip(job.export("viewer").path)
        assert [channel["name"] for channel in run["image"]["channels"]] == ["ch1", "ch2"]
        entry = run["sections"][0]
        planes = tifffile.imread(path).astype(np.float32)
        assert tuple(entry["size"]) == planes.shape[:0:-1] and len(entry["channel_limits"]) == 2
        for channel, plane in enumerate(planes):
            stretched = (plane - plane.min()) / np.ptp(plane) * 255
            tile = decoded(archive, f"sections/000/tiles/0/0_0_{channel}.jpg").astype(np.float32)
            rows, cols = min(tile.shape[0], plane.shape[0]), min(tile.shape[1], plane.shape[1])
            assert np.abs(tile[:rows, :cols] - stretched[:rows, :cols]).mean() < 2.0
