"""A slab of the real Allen mouse atlas held in the repository, and sections
cut from it under a KNOWN residual field.

``tests/data/allen/atlas_50um_slab.npz`` is 40 coronal planes (50 um voxels,
5.0 to 7.0 mm from the front of the volume: the back of the striatum and the
front of the thalamus) of the Allen CCFv3 template and annotation with BrainGlobe's
structure table (``atlas.json`` holds Allen's terms, the citation and how it
was made). The tests open it as the atlas of their jobs, with no download:
the planes differ along the slab (the striatum shrinks, the thalamus grows),
so a section says which plane it was cut at and a wrong depth fits worse.

A section is made by pushing the linearly placed atlas through a chosen field
``u`` in the documented convention: section pixel p shows the placed-atlas
point ``p + u(p)`` (u in millimetres), rendered as a brightfield stain.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from langslice.core.atlas.atlas import BrainAtlas, BrainGlobeFacts, Structure
from langslice.core.atlas.planes import SlicePlane
from langslice.core.geometry.placement import Placement

FOLDER = Path(__file__).resolve().parent / "data" / "allen"
ROOT, CTX, STR, TH, HY, VS, VL = 997, 688, 477, 549, 1097, 73, 81
SECTION_MM_PER_PX = 0.025
PIXELS_TO_PLANE = np.array([[0.5, 0.0, 3.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]])
SECTION_SIZE = (440, 316)
VOXEL_MM = 0.05
PLANES = 40
REFERENCE_PLANE = 20


@cache
def _volumes() -> tuple[np.ndarray, np.ndarray, tuple[Structure, ...]]:
    held = np.load(FOLDER / "atlas_50um_slab.npz")
    template = held["template"].astype(np.float32)
    template.setflags(write=False)
    annotation = held["annotation"]
    annotation.setflags(write=False)
    return template, annotation, tuple(json.loads(str(held["structures"])))


def AllenSlab() -> BrainAtlas:
    """The slab as the atlas a job opens."""
    template, annotation, structures = _volumes()
    facts = BrainGlobeFacts(
        atlas_name="allen_mouse_50um_slab",
        orientation="asr",
        resolution=(50.0, 50.0, 50.0),
        shape=(PLANES, 160, 228),
        species="Mus musculus",
        structures=structures,
    )
    return BrainAtlas.from_arrays(facts, {"template": template, "annotation": annotation})


def allen_slab(_name: str) -> BrainAtlas:
    """The slab for any atlas name: the loader a job is opened with, and the
    one a kernel's child process imports by reference
    (``tests.allen_slab:allen_slab``)."""
    return AllenSlab()


def ids_of(acronym: str) -> np.ndarray:
    """The ids of the structure *acronym* and of every structure below it."""
    atlas = AllenSlab()
    root = next(uid for uid, row in atlas.structures.items() if row["acronym"] == acronym)
    return np.array(
        [uid for uid, row in atlas.structures.items() if root in row["structure_id_path"]]
    )


def plane_labels(index: int) -> np.ndarray:
    """The leaf labels of coronal plane *index*."""
    return np.asarray(AllenSlab().annotation[index])


def in_region(labels: np.ndarray, acronym: str) -> np.ndarray:
    """Which of *labels* lie in *acronym* or below it."""
    return np.isin(labels, ids_of(acronym))


def plane_of(position_mm: float) -> int:
    """The index of the plane cut at *position_mm* from the anterior edge."""
    return round(position_mm / VOXEL_MM)


def placement() -> Placement:
    return Placement.on_pixels(
        "coronal", SlicePlane(REFERENCE_PLANE * VOXEL_MM), PIXELS_TO_PLANE, SECTION_MM_PER_PX
    )


def bump_field(
    centres: list[tuple[float, float, float, float, float]],
    size: tuple[int, int] = SECTION_SIZE,
) -> np.ndarray:
    """Sum of Gaussian bumps (cx, cy, sigma_px, dx_mm, dy_mm) on the section grid."""
    width, height = size
    yy, xx = np.indices((height, width), dtype=np.float64)
    field = np.zeros((height, width, 2))
    for cx, cy, sigma, dx, dy in centres:
        weight = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
        field[..., 0] += dx * weight
        field[..., 1] += dy * weight
    return field


def SMOOTH_FIELD() -> np.ndarray:
    return bump_field([(160, 150, 55, 0.09, 0.03), (290, 170, 50, -0.05, -0.07)])


def render_section(
    atlas: BrainAtlas,
    field_mm: np.ndarray,
    *,
    remove: np.ndarray | None = None,
    seed: int = 0,
    plane: int = REFERENCE_PLANE,
) -> tuple[Image.Image, np.ndarray]:
    """(brightfield RGB section, its true leaf labels) of atlas plane *plane*
    under *field_mm*.

    *remove* blanks section pixels to slide background (missing tissue).
    """
    width, height = SECTION_SIZE
    yy, xx = np.indices((height, width), dtype=np.float64)
    qx = xx + field_mm[..., 0] / SECTION_MM_PER_PX
    qy = yy + field_mm[..., 1] / SECTION_MM_PER_PX
    inverse = PIXELS_TO_PLANE
    nx = (inverse[0, 0] * qx + inverse[0, 1] * qy + inverse[0, 2]).astype(np.float32)
    ny = (inverse[1, 0] * qx + inverse[1, 1] * qy + inverse[1, 2]).astype(np.float32)
    template = np.asarray(atlas.template[plane], dtype=np.float32)
    leaf = np.asarray(atlas.annotation[plane])
    ids, index = np.unique(leaf, return_inverse=True)
    picked = cv2.remap(
        index.reshape(leaf.shape).astype(np.float32), nx, ny, cv2.INTER_NEAREST, borderValue=0
    )
    labels = ids[picked.astype(np.int64)]
    values = cv2.remap(template, nx, ny, cv2.INTER_LINEAR, borderValue=0)
    brightness = 236.0 - 0.85 * values
    brightness[labels == 0] = 236.0
    if remove is not None:
        brightness[remove] = 236.0
        labels = np.where(remove, 0, labels)
    rng = np.random.default_rng(seed)
    brightness = np.clip(brightness + rng.normal(0, 2.0, brightness.shape), 0, 255)
    gray = brightness.astype(np.uint8)
    return Image.fromarray(np.stack([gray] * 3, axis=-1)), labels


def toy_atlas(
    template: np.ndarray,
    annotation: np.ndarray | None = None,
    *,
    orientation: str = "asr",
    resolution: tuple[float, float, float] = (25.0, 25.0, 25.0),
    structures: tuple[Structure, ...] = (),
) -> BrainAtlas:
    """A small atlas of *template* and *annotation* (the template's shape of zeros when None)."""
    labels = np.zeros(template.shape, np.uint32) if annotation is None else annotation
    shape = (int(template.shape[0]), int(template.shape[1]), int(template.shape[2]))
    facts = BrainGlobeFacts(
        atlas_name="toy",
        orientation=orientation,
        resolution=resolution,
        shape=shape,
        structures=structures,
    )
    return BrainAtlas.from_arrays(facts, {"template": template, "annotation": labels})
