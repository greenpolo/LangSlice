"""Six real Nissl plates of the Allen Reference Atlas, with Allen's answer.

``tests/data/allen`` holds six coronal plates of the brain the Allen
Reference Atlas was drawn on (olfactory bulb to cerebellum), shrunk to 800
pixels, and for each the alignment Allen made of it to CCFv3
(``plates.json``; its ``terms`` and ``citation`` are Allen's). That
alignment is an exact affine, so every pixel's atlas point is known: a
position, a pair of cutting angles and an in-plane fit are each scored
against it. The tissue is real: stain, folds, and a brain that is not the
average the atlas is.

The atlas (``allen_mouse_25um``) is read from BrainGlobe's folder on this
machine and never downloaded by a test: :func:`atlas_or_skip` skips, by
name, where it is not installed. What LangSlice derives from it once
(``ATLAS_CACHE``) is kept in the machine's temporary folder, apart from the
user's own cache.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from PIL import Image

ATLAS_NAME = "allen_mouse_25um"
ATLAS_CACHE = Path(tempfile.gettempdir()) / "langslice-test-atlas-cache"
FOLDER = Path(__file__).resolve().parent / "data" / "allen"
BACKGROUND_GREY = 225
SCORED_EVERY_PX = 8


@dataclass(frozen=True)
class Plate:
    """One plate and Allen's alignment of it."""

    name: str
    size: tuple[int, int]
    pixel_size_um: float
    position_mm: float
    pitch_deg: float
    yaw_deg: float
    corner_um: tuple[float, float, float]
    across_um: tuple[float, float, float]
    down_um: tuple[float, float, float]

    def atlas_um(self, xy: np.ndarray) -> np.ndarray:
        """Allen's atlas point, micrometres in the atlas's axis order, of
        each image pixel ``[x, y]`` of *xy* (``(N, 2)``)."""
        width, height = self.size
        return (
            np.asarray(self.corner_um)
            + np.outer(xy[:, 0] / width, self.across_um)
            + np.outer(xy[:, 1] / height, self.down_um)
        )

    def tissue_pixels(self) -> np.ndarray:
        """``(N, 2)``: a grid of the plate's pixels that show tissue."""
        grey = np.asarray(Image.open(FOLDER / self.name).convert("L"))
        ys, xs = np.mgrid[
            SCORED_EVERY_PX // 2 : grey.shape[0] : SCORED_EVERY_PX,
            SCORED_EVERY_PX // 2 : grey.shape[1] : SCORED_EVERY_PX,
        ]
        shown = grey[ys, xs] < BACKGROUND_GREY
        return np.stack([xs[shown], ys[shown]], axis=-1).astype(np.float64)


@cache
def atlas_or_skip() -> Any:
    """The real atlas as BrainGlobe holds it on this machine; the test is
    skipped, saying so, where it is not installed."""
    from brainglobe_atlasapi import BrainGlobeAtlas
    from brainglobe_atlasapi.list_atlases import get_downloaded_atlases

    if ATLAS_NAME not in get_downloaded_atlases():
        pytest.skip(f"{ATLAS_NAME} is not installed on this machine: the real-atlas tests need it")

    return BrainGlobeAtlas(ATLAS_NAME, check_latest=False)


@cache
def plates() -> tuple[Plate, ...]:
    held = json.loads((FOLDER / "plates.json").read_text(encoding="utf-8"))
    return tuple(
        Plate(
            name=row["name"],
            size=(int(row["size"][0]), int(row["size"][1])),
            pixel_size_um=float(row["pixel_size_um"]),
            position_mm=float(row["position_mm"]),
            pitch_deg=float(row["angles_deg"]["pitch"]),
            yaw_deg=float(row["angles_deg"]["yaw"]),
            corner_um=tuple(row["anchoring_um"][0:3]),
            across_um=tuple(row["anchoring_um"][3:6]),
            down_um=tuple(row["anchoring_um"][6:9]),
        )
        for row in held["plates"]
    )


def allen_positions() -> dict[str, float]:
    return {plate.name: plate.position_mm for plate in plates()}


@contextmanager
def allen_job(**kwargs: Any) -> Iterator[Any]:
    """A job on the six plates in a folder of its own, on the real atlas."""
    import langslice

    atlas_or_skip()
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root,
        mock.patch.dict("os.environ", {"LANGSLICE_ATLAS_CACHE": str(ATLAS_CACHE)}),
    ):
        folder = Path(root) / "stack"
        folder.mkdir()
        for plate in plates():
            shutil.copy(FOLDER / plate.name, folder / plate.name)
        kwargs.setdefault("tasks", ["position", "transform", "nonlinear"])
        kwargs.setdefault("atlas", ATLAS_NAME)
        kwargs.setdefault("pixel_size_um", {plate.name: plate.pixel_size_um for plate in plates()})
        with langslice.create_job(folder, **kwargs) as job:
            yield job


def error_um(job: Any, plate: Plate, registration: Any = None) -> dict[str, float]:
    """How far the plate's tissue, as the job holds it (or as *registration*
    would leave it), lies from Allen's alignment: the median and
    95th-centile distance within the plane and the mean distance along the
    slicing axis, micrometres."""
    pixels = plate.tissue_pixels()
    truth = plate.atlas_um(pixels)
    section = job.section(plate.name)
    found = np.asarray(
        section.transform_points(pixels, src="file", dst="atlas_um")
        if registration is None
        else section.transform_points(
            pixels, src="file", dst="atlas_um", registration=registration
        ),
        dtype=np.float64,
    )
    in_plane = np.linalg.norm(found[:, 1:] - truth[:, 1:], axis=-1)
    return {
        "median_um": float(np.nanmedian(in_plane)),
        "p95_um": float(np.nanpercentile(in_plane, 95)),
        "depth_um": float(np.nanmean(np.abs(found[:, 0] - truth[:, 0]))),
    }
