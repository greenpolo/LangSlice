"""The Review tab's deep-zoom tiles: what the tile routes serve and what a tile holds."""

from __future__ import annotations

import io
import json
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np
import pytest
from PIL import Image

from langslice.core.pictures.tiles import Pyramid
from langslice.gui.forms.export import Exports, ExportStatus
from langslice.gui.pictures.render import RenderPool
from langslice.gui.pictures.tiles import TILE_PX, NoTile, tile_box
from langslice.gui.server import GuiServer
from langslice.gui.watch.jobs import JobList
from langslice.job.exports.exporter import Progress, Written
from tests.allen_slab import AllenSlab
from tests.slab_job import PIXEL_SIZE_UM, write_sections

ENLARGED = 24


@dataclass(frozen=True)
class Served:
    """A running window on one job of slab sections enlarged ``ENLARGED`` times, so that its
    deepest tiles are read from the image file past its working copy."""

    server: GuiServer
    host: str
    base: str

    def get(self, resource: str) -> Any:
        return self.server.answer(self.base + resource, self.host)

    def picture(self, resource: str) -> np.ndarray:
        answer = self.get(resource)
        assert not isinstance(answer, int), (resource, answer)
        return np.asarray(Image.open(io.BytesIO(answer[0])))


@pytest.fixture(scope="module")
def served() -> Iterator[Served]:
    import langslice
    import langslice.verbs.jobs as jobs

    atlas = AllenSlab()
    make_context = jobs.context

    def context_on_slab(*args: Any, **kwargs: Any) -> Any:
        kwargs["atlas_loader"] = lambda _name: atlas
        return make_context(*args, **kwargs)

    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root,
        mock.patch.object(jobs, "context", context_on_slab),
        mock.patch.dict("os.environ", {"HOME": root, "USERPROFILE": root}),
    ):
        folder = Path(root) / "stack"
        write_sections(folder)
        for path in folder.glob("*.png"):
            small = Image.open(path)
            size = (small.width * ENLARGED, small.height * ENLARGED)
            small.resize(size, Image.Resampling.BICUBIC).save(path)
        with langslice.create_job(
            folder,
            preprocess="none",
            tasks=["position", "transform", "nonlinear"],
            pixel_size_um=PIXEL_SIZE_UM / ENLARGED,
        ) as job:
            job_folder = Path(job.folder)
        server = GuiServer(
            JobList([job_folder]), renders=RenderPool(atlas_loader=lambda _name: atlas)
        )
        server.start()
        try:
            yield Served(server, f"127.0.0.1:{server.port}", f"/{server.token}/")
        finally:
            server.close()


def _pyramid(served: Served) -> dict[str, Any]:
    answer = served.get("jobs/0/tiles/s1.png")
    assert not isinstance(answer, int)
    return json.loads(answer[0])


def test_the_tile_routes_serve_only_the_listed_job_s_sections(served: Served) -> None:
    pyramid = _pyramid(served)
    assert pyramid["width"] > pyramid["base"][0] and pyramid["tile"] == TILE_PX
    top = pyramid["max_level"]
    assert served.get("jobs/0/tiles/elsewhere.png") == 404
    assert served.get("jobs/0/tiles/elsewhere.png/3/0_0.jpg") == 404
    assert served.get("jobs/4/tiles/s1.png") == 404
    assert served.get(f"jobs/0/tiles/s1.png/{top + 1}/0_0.jpg") == 404
    assert served.get(f"jobs/0/tiles/s1.png/{top}/99_0.jpg") == 404
    assert served.get("jobs/0/tiles/s1.png/0/0_0.png") == 404
    stranger = served.server.answer("/not-the-token/jobs/0/tiles/s1.png", served.host)
    assert stranger == 404
    region = served.get("jobs/0/tiles/s1.png/region?x=0.5&y=0.5")
    assert not isinstance(region, int) and json.loads(region[0])["acronym"]
    off = served.get("jobs/0/tiles/s1.png/region?x=0.01&y=0.01")
    assert not isinstance(off, int) and json.loads(off[0]) == {}
    assert served.get("jobs/0/tiles/s1.png/region?x=left&y=0.5") == 400


def test_a_deeper_tile_holds_the_same_section_at_more_pixels(served: Served) -> None:
    pyramid = _pyramid(served)
    top = pyramid["max_level"]
    below = round(np.log2(pyramid["width"] / pyramid["base"][0]))
    whole_level = top - below
    whole = served.picture(f"jobs/0/tiles/s1.png/{whole_level}/0_0.jpg").astype(np.float64)
    for level in range(whole_level + 1, top + 1):
        step = 2 ** (level - whole_level)
        col = row = step // 2
        deep = served.picture(f"jobs/0/tiles/s1.png/{level}/{col}_{row}.jpg")
        assert deep.shape == (TILE_PX, TILE_PX, 3) and deep.std() > 10
        shrunk = cv2.resize(deep, (TILE_PX // step,) * 2, interpolation=cv2.INTER_AREA)
        x0, y0 = col * TILE_PX // step, row * TILE_PX // step
        same = whole[y0 : y0 + shrunk.shape[0], x0 : x0 + shrunk.shape[1]]
        assert np.abs(shrunk.astype(np.float64) - same).mean() < 3.0


def test_borders_are_drawn_at_each_tile_s_resolution(served: Served) -> None:
    pyramid = _pyramid(served)
    top = pyramid["max_level"]
    below = round(np.log2(pyramid["width"] / pyramid["base"][0]))
    whole_level = top - below
    whole = served.picture(f"jobs/0/tiles/s1.png/{whole_level}/0_0.webp")[..., 3] > 128
    step = 2 ** (top - whole_level)
    col = row = step // 2
    deep = served.picture(f"jobs/0/tiles/s1.png/{top}/{col}_{row}.webp")
    assert deep.shape == (TILE_PX, TILE_PX, 4)
    lines = deep[..., 3] > 128
    x0, y0 = col * TILE_PX // step, row * TILE_PX // step
    same = whole[y0 : y0 + TILE_PX // step, x0 : x0 + TILE_PX // step]
    assert 0 < lines.mean() < 0.7 * same.mean()
    rows = ("".join("1" if on else "0" for on in line) for line in lines)
    runs = [len(run) for row_text in rows for run in row_text.split("0") if run]
    assert np.median(runs) <= 3


def test_a_tile_box_follows_openseadragon_s_levels() -> None:
    pyramid = Pyramid(base=(1000, 600), full_size=(4000, 2400), levels_below=2, file_px=3.5)
    full = tile_box(pyramid, 12, 1, 0)
    assert full.size == (TILE_PX, TILE_PX)
    assert full.box == pytest.approx((128.0, 0.0, 256.0, 128.0))
    corner = tile_box(pyramid, 10, 1, 1)
    assert corner.size == (1000 - TILE_PX, 600 - TILE_PX)
    assert corner.box == pytest.approx((512.0, 512.0, 1000.0, 600.0))
    assert tile_box(pyramid, 0, 0, 0).size == (1, 1)
    for level, col, row in ((13, 0, 0), (10, 2, 0), (12, 0, 5), (-1, 0, 0)):
        with pytest.raises(NoTile):
            tile_box(pyramid, level, col, row)


def test_a_running_export_says_how_many_sections_it_has_written(tmp_path: Path) -> None:
    """The Export panel reads how far a running export is from its state."""
    halfway = threading.Event()
    finish = threading.Event()

    def run(_folder: Path, _kind: str, _landmarks: int, progress: Progress) -> Written:
        progress(1, 3)
        halfway.set()
        finish.wait(5)
        progress(3, 3)
        return Written(path=str(tmp_path), sections=["a", "b", "c"])

    exports = Exports(run)
    exports.start(tmp_path, "fiji")
    assert halfway.wait(5)
    running = exports.state(tmp_path)
    assert running.state == ExportStatus.RUNNING and (running.done, running.total) == (1, 3)
    finish.set()
    for _ in range(100):
        if exports.state(tmp_path).state == ExportStatus.DONE:
            break
        time.sleep(0.05)
    assert exports.state(tmp_path).state == ExportStatus.DONE
