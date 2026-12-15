"""Sections cut out of the real Allen mouse atlas, with the answer known.

Each section is one coronal plane of ``allen_mouse_25um``'s reference image
at a known position, turned, shifted and stretched by a known in-plane map,
bent by a known smooth field, and saved at ``PIXEL_SIZE_UM`` with noise. A
fit is scored against where each pixel really came from, worked out here
from how the section was drawn, with no LangSlice code in the answer.

The convention is the synthetic sections' (``tests/deformable_synthetic``):
section pixel ``p`` shows the placed-atlas point ``p + u(p)``, ``u`` in
millimetres, and the placed atlas is the atlas plane carried by
``plane_to_section_px``.

The atlas is read from BrainGlobe's folder on this machine and never
downloaded by a test: :func:`atlas_or_skip` skips, by name, where it is not
installed. What LangSlice derives from it once (``ATLAS_CACHE``) is kept in
the machine's temporary folder, apart from the user's own cache.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any
from unittest import mock

import cv2
import numpy as np
import pytest
from PIL import Image

ATLAS_NAME = "allen_mouse_25um"
ATLAS_UM = 25.0
PIXEL_SIZE_UM = 20.0
SECTION_SIZE = (640, 480)
NOISE_GREY_LEVELS = 3.0
ATLAS_CACHE = Path(tempfile.gettempdir()) / "langslice-test-atlas-cache"


@dataclass(frozen=True)
class Cut:
    """One section's truth: where it was cut and how it lies on its slide."""

    name: str
    position_mm: float
    turn_deg: float
    shift_px: tuple[float, float]
    stretch: tuple[float, float]
    bumps: tuple[tuple[float, float, float, float, float], ...]
    """Gaussian bumps of the bend: ``(cx_px, cy_px, sigma_px, dx_mm, dy_mm)``."""

    @property
    def plane_index(self) -> int:
        return round(self.position_mm * 1000.0 / ATLAS_UM)

    def plane_to_section_px(self) -> np.ndarray:
        """The 3x3 map from atlas-plane pixels to section pixels, before the
        bend: the atlas plane scaled to the section's pixel size, stretched,
        turned about the section's centre and shifted."""
        width, height = SECTION_SIZE
        scale = ATLAS_UM / PIXEL_SIZE_UM
        rows, cols = 320, 456
        centre_atlas = np.array([(cols - 1) / 2.0, (rows - 1) / 2.0])
        centre_section = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
        angle = np.deg2rad(self.turn_deg)
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        linear = turn @ np.diag([scale * self.stretch[0], scale * self.stretch[1]])
        matrix = np.eye(3)
        matrix[:2, :2] = linear
        matrix[:2, 2] = centre_section + np.asarray(self.shift_px) - linear @ centre_atlas
        return matrix

    def field_mm(self) -> np.ndarray:
        """``(H, W, 2)``: the bend ``u`` on the section's pixels, millimetres."""
        width, height = SECTION_SIZE
        yy, xx = np.indices((height, width), dtype=np.float64)
        field = np.zeros((height, width, 2))
        for cx, cy, sigma, dx, dy in self.bumps:
            weight = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
            field[..., 0] += dx * weight
            field[..., 1] += dy * weight
        return field

    def atlas_px_under(self, section_xy: np.ndarray) -> np.ndarray:
        """The atlas-plane pixel ``[x, y]`` each section pixel of
        *section_xy* (``(..., 2)``) shows."""
        field = self.field_mm().astype(np.float32)
        x = section_xy[..., 0].astype(np.float32)
        y = section_xy[..., 1].astype(np.float32)
        pushed = cv2.remap(field, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        placed = np.stack(
            [
                section_xy[..., 0] + pushed[..., 0] * 1000.0 / PIXEL_SIZE_UM,
                section_xy[..., 1] + pushed[..., 1] * 1000.0 / PIXEL_SIZE_UM,
                np.ones(section_xy.shape[:-1]),
            ],
            axis=-1,
        )
        return (placed @ np.linalg.inv(self.plane_to_section_px()).T)[..., :2]


CUTS = (
    Cut("r0.png", 3.2, 3.0, (8.0, -6.0), (1.00, 1.00), ((250, 200, 70, 0.14, 0.05),)),
    Cut("r1.png", 5.4, -4.0, (-10.0, 5.0), (1.04, 0.97), ((380, 260, 80, -0.10, -0.12),)),
    Cut("r2.png", 7.0, 2.0, (4.0, 9.0), (0.97, 1.03), ((300, 180, 60, 0.08, -0.10),)),
    Cut("r3.png", 8.6, -2.5, (-5.0, -8.0), (1.02, 1.01), ((340, 240, 75, -0.12, 0.06),)),
)
POSITIONS = {cut.name: cut.position_mm for cut in CUTS}


@cache
def atlas_or_skip() -> Any:
    """The real atlas as BrainGlobe holds it on this machine; the test is
    skipped, saying so, where it is not installed."""
    from brainglobe_atlasapi import BrainGlobeAtlas
    from brainglobe_atlasapi.list_atlases import get_downloaded_atlases

    if ATLAS_NAME not in get_downloaded_atlases():
        pytest.skip(f"{ATLAS_NAME} is not installed on this machine: the real-atlas tests need it")

    return BrainGlobeAtlas(ATLAS_NAME, check_latest=False)


def grey_plane(atlas: Any, index: int) -> np.ndarray:
    """Coronal plane *index* of the reference image as 0..255 floats."""
    plane = np.asarray(atlas.reference[index], dtype=np.float32)
    top = float(np.percentile(np.asarray(atlas.reference[::8, ::8, ::8]), 99.8))
    return np.clip(plane / top, 0.0, 1.0) * 255.0


def render(atlas: Any, cut: Cut, seed: int) -> Image.Image:
    """*cut*'s section: bright tissue on a dark slide, as the reference
    image shows it."""
    width, height = SECTION_SIZE
    yy, xx = np.indices((height, width), dtype=np.float64)
    under = cut.atlas_px_under(np.stack([xx, yy], axis=-1)).astype(np.float32)
    drawn = cv2.remap(
        grey_plane(atlas, cut.plane_index),
        under[..., 0],
        under[..., 1],
        cv2.INTER_LINEAR,
        borderValue=0,
    )
    noise = np.random.default_rng(seed).normal(0.0, NOISE_GREY_LEVELS, drawn.shape)
    grey = np.clip(drawn + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([grey] * 3, axis=-1))


def write_sections(folder: Path) -> None:
    atlas = atlas_or_skip()
    folder.mkdir(parents=True)
    for seed, cut in enumerate(CUTS):
        render(atlas, cut, seed).save(folder / cut.name)


@contextmanager
def real_job(**kwargs: Any) -> Iterator[Any]:
    """A job on the real-atlas sections in a folder of its own."""
    import langslice

    atlas_or_skip()
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root,
        mock.patch.dict("os.environ", {"LANGSLICE_ATLAS_CACHE": str(ATLAS_CACHE)}),
    ):
        folder = Path(root) / "stack"
        write_sections(folder)
        kwargs.setdefault("tasks", ["position", "transform", "nonlinear"])
        kwargs.setdefault("atlas", ATLAS_NAME)
        with langslice.create_job(
            folder, pixel_size_um=PIXEL_SIZE_UM, preprocess="none", **kwargs
        ) as job:
            yield job


def error_um(job: Any, cut: Cut, proposal: Any = None, step_px: int = 8) -> dict[str, float]:
    """How far *cut*'s section, as the job holds it (or as *proposal* would
    leave it), lies from where it was cut: over the tissue, the median and
    95th-centile distance in the plane, and the distance along the slicing
    axis, micrometres."""
    atlas = atlas_or_skip()
    width, height = SECTION_SIZE
    ys, xs = np.mgrid[step_px // 2 : height : step_px, step_px // 2 : width : step_px]
    pixels = np.stack([xs, ys], axis=-1).astype(np.float64)
    truth = cut.atlas_px_under(pixels)
    labels = np.asarray(atlas.annotation[cut.plane_index], dtype=np.float32)
    seen = cv2.remap(
        labels,
        truth[..., 0].astype(np.float32),
        truth[..., 1].astype(np.float32),
        cv2.INTER_NEAREST,
    )
    inside = seen > 0
    section = job.section(cut.name)
    points = pixels[inside]
    found = (
        section.to_atlas_um(points, grid="file")
        if proposal is None
        else proposal.section.map_points(points, src="file", dst="atlas_um", proposal=proposal)
    )
    found = np.asarray(found, dtype=np.float64)
    true_um = np.stack(
        [
            np.full(int(inside.sum()), cut.position_mm * 1000.0),
            truth[inside][:, 1] * ATLAS_UM,
            truth[inside][:, 0] * ATLAS_UM,
        ],
        axis=-1,
    )
    in_plane = np.linalg.norm(found[:, 1:] - true_um[:, 1:], axis=-1)
    return {
        "median_um": float(np.median(in_plane)),
        "p95_um": float(np.percentile(in_plane, 95)),
        "depth_um": float(np.abs(found[:, 0] - true_um[:, 0]).mean()),
    }
