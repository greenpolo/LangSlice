"""A tiny synthetic atlas and sections deformed by a KNOWN residual field.

The atlas is six coronal planes (50 um voxels) of nested ellipses with a
structure tree, colors and a textured template. The planes differ: from the
anterior plane back the striatum and the lateral ventricle grow, the thalamus
shrinks and the hypothalamus rises, so a section says which plane it was cut
at and a wrong depth fits worse than the right one. Plane ``REFERENCE_PLANE``
is the plane the single-section tests cut. Every structure's full name differs
from its acronym. A section is made by pushing the linearly placed atlas
through a chosen field ``u`` in the documented convention: section pixel p
shows the placed-atlas point ``p + u(p)`` (u in millimetres), rendered as a
brightfield stain.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import cv2
import numpy as np
from PIL import Image

from langslice.core.atlas.planes import PlaneCut
from langslice.core.fits.deformable.geometry import Placement

CTX, STR, TH, HY, VS, VL = 2, 3, 4, 5, 73, 81
SECTION_MM_PER_PX = 0.025
ATLAS_TO_SECTION = np.array([[2.0, 0.0, 10.0], [0.0, 2.0, 8.0], [0.0, 0.0, 1.0]])
SECTION_SIZE = (340, 260)
PLANES = 6
REFERENCE_PLANE = 2
VOXEL_MM = 0.05
NAMES = {
    1: ("root", "root"),
    CTX: ("CTX", "Cerebral cortex"),
    STR: ("STR", "Striatum"),
    TH: ("TH", "Thalamus"),
    HY: ("HY", "Hypothalamus"),
    VS: ("VS", "ventricular systems"),
    VL: ("VL", "lateral ventricle"),
}


def plane_labels(index: int) -> np.ndarray:
    """The labels of coronal plane *index*, which no other plane repeats."""
    plane = np.zeros((120, 160), dtype=np.int32)
    cv2.ellipse(plane, (80, 62), (70, 52), 0, 0, 360, CTX, -1)
    cv2.ellipse(plane, (52, 58), (16 + 3 * index, 12 + 2 * index), 0, 0, 360, STR, -1)
    cv2.ellipse(plane, (108, 62), (24 - 2 * index, 22 - 2 * index), 0, 0, 360, TH, -1)
    cv2.ellipse(plane, (80, 100 - index), (24, 9), 0, 0, 360, HY, -1)
    cv2.ellipse(plane, (54, 38), (7 + index, 4), 0, 0, 360, VL, -1)
    return plane


def plane_template(labels: np.ndarray) -> np.ndarray:
    """The grey template of one plane's *labels*."""
    gray = {0: 0.0, CTX: 110.0, STR: 190.0, TH: 55.0, HY: 160.0, VL: 8.0}
    template = np.zeros(labels.shape, dtype=np.float32)
    for uid, value in gray.items():
        template[labels == uid] = value
    yy, xx = np.indices(labels.shape)
    texture = 18.0 * np.sin(xx / 4.0) * np.cos(yy / 5.0)
    template = np.where(labels > 0, np.clip(template + texture * (labels != VL), 0, 255), 0)
    return cv2.GaussianBlur(template.astype(np.float32), (0, 0), 0.7)


def plane_of(position_mm: float) -> int:
    """The index of the plane cut at *position_mm* from the anterior edge."""
    return round(position_mm / VOXEL_MM)


class SyntheticAtlas:
    atlas_name = "synthetic_ellipses_50um"
    orientation = "asr"
    resolution = (50.0, 50.0, 50.0)
    metadata = {"species": "mouse"}

    def __init__(self) -> None:
        planes = [plane_labels(index) for index in range(PLANES)]
        self.annotation = np.stack(planes)
        self.template = np.stack([plane_template(plane) for plane in planes])
        self.reference = self.template
        colors = {
            1: (200, 200, 200),
            CTX: (50, 160, 60),
            STR: (120, 160, 220),
            TH: (240, 120, 120),
            HY: (230, 80, 200),
            VS: (170, 170, 170),
            VL: (150, 150, 150),
        }
        paths = {
            1: [1],
            CTX: [1, CTX],
            STR: [1, STR],
            TH: [1, TH],
            HY: [1, HY],
            VS: [1, VS],
            VL: [1, VS, VL],
        }
        self.structures = {
            uid: {
                "id": uid,
                "acronym": NAMES[uid][0],
                "name": NAMES[uid][1],
                "structure_id_path": paths[uid],
                "rgb_triplet": list(colors[uid]),
            }
            for uid in paths
        }


def placement() -> Placement:
    return Placement(
        atlas_name=SyntheticAtlas.atlas_name,
        cut=PlaneCut("coronal", REFERENCE_PLANE * VOXEL_MM),
        atlas_to_section=ATLAS_TO_SECTION,
        section_mm_per_px=SECTION_MM_PER_PX,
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
    return bump_field([(130, 120, 45, 0.09, 0.03), (230, 140, 40, -0.05, -0.07)])


def render_section(
    atlas: SyntheticAtlas,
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
    inverse = np.linalg.inv(ATLAS_TO_SECTION)
    nx = (inverse[0, 0] * qx + inverse[0, 1] * qy + inverse[0, 2]).astype(np.float32)
    ny = (inverse[1, 0] * qx + inverse[1, 1] * qy + inverse[1, 2]).astype(np.float32)
    template = atlas.template[plane]
    labels_native = atlas.annotation[plane].astype(np.float32)
    values = cv2.remap(template, nx, ny, cv2.INTER_LINEAR, borderValue=0)
    labels = cv2.remap(labels_native, nx, ny, cv2.INTER_NEAREST, borderValue=0).astype(np.int32)
    brightness = 236.0 - 0.85 * values
    brightness[labels == 0] = 236.0
    if remove is not None:
        brightness[remove] = 236.0
        labels = np.where(remove, 0, labels)
    rng = np.random.default_rng(seed)
    brightness = np.clip(brightness + rng.normal(0, 2.0, brightness.shape), 0, 255)
    gray = brightness.astype(np.uint8)
    return Image.fromarray(np.stack([gray] * 3, axis=-1)), labels


def fit_section(section_image, atlas, placement, settings=None, **options):
    """Prepare, run and record one fit (options as ``prepare_fit``)."""
    from langslice.core.fits.deformable.building import finish_fit
    from langslice.core.fits.deformable.settings import FitSettings
    from langslice.engines._fireants.engine import run_engine
    from langslice.engines._shared.stain import prepare_fit

    prepared = prepare_fit(section_image, atlas, placement, settings or FitSettings(), **options)
    return finish_fit(prepared, run_engine(prepared.inputs, prepared.settings))


def input_fingerprint(arrays: Sequence[np.ndarray], numbers: str = "") -> tuple[str, list[float]]:
    """What a fit is handed, comparable across library releases: integer and
    boolean arrays, every shape and *numbers* hashed exactly; each float array
    as its sum and sum of squares, to compare with :func:`same_inputs` (a SciPy
    release moves a filtered edge channel by ~1e-6 per pixel)."""
    arrays = [np.ascontiguousarray(a) for a in arrays]
    floats = [a.astype(np.float64) for a in arrays if a.dtype.kind == "f"]
    exact = b"".join(
        str((a.shape, a.dtype.str)).encode() + (b"" if a.dtype.kind == "f" else a.tobytes())
        for a in arrays
    )
    sums = [s for a in floats for s in (float(a.sum()), float((a * a).sum()))]
    return hashlib.sha1(exact + numbers.encode()).hexdigest()[:16], sums


def same_inputs(fingerprint: tuple[str, list[float]], expected: tuple[str, list[float]]) -> bool:
    return (
        fingerprint[0] == expected[0]
        and len(fingerprint[1]) == len(expected[1])
        and bool(np.allclose(fingerprint[1], expected[1], rtol=1e-5, atol=0, equal_nan=True))
    )
