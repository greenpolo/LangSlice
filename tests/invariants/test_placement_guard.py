"""Where every section sits, and every file each export writes of it, is as it was.

``tests/data/placement_guard.json.gz`` (gzipped JSON) holds, for every section of two jobs (the
job on the Allen slab and the six Allen plates, flipped, turned, cut at angles, moved in plane
with shear and one deformed), the points that follow from its placement and every file each
export format writes, as the code made them when the entry was recorded. The test makes them
again and asks for equality: points to 1e-9, exports number for number (the folder the job
was made in read as ``<root>``). A JSON or text file is compared whole; an image by its shape,
its type and, for a label image, the label ids it holds; an ImageJ ROI by its name, its number
of points and its bounds; a zarr array by its ``.zarray`` and its values as an image. The slab
job writes every format but ABBA (whose atlas is Allen's CCFv3 alone); the plates write
QuickNII, VisuAlign and ABBA. Regenerating the file is not a fix for a failure here.

The file's ``made_by`` names the commit each entry was made by. :func:`record` writes an entry:
the tests call it when ``LANGSLICE_RECORD_GUARD`` holds the commit of the code they run on, and
only that code may make the file.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import zarr
from PIL import Image
from roifile import ImagejRoi

from tests.allen_plates import allen_job, allen_positions, plates
from tests.slab_job import POSITIONS, moved_placement, slab_job

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "placement_guard.json.gz"
RECORD_FLAG = "LANGSLICE_RECORD_GUARD"
TOLERANCE = 1e-9
SLAB_ORIENTATION = {
    "s0.png": {"flip": True, "rotation_deg": 0},
    "s1.png": {"flip": False, "rotation_deg": 90},
    "s2.png": {"flip": True, "rotation_deg": 270},
}
SLAB_PARAMETERS = {
    "s0.png": {"shift_mm": (0.05, -0.03), "rotate_deg": 7.0, "scale": (1.05, 0.97), "shear": 0.04},
    "s1.png": {"shift_mm": (-0.02, 0.04), "rotate_deg": -11.0, "scale": 0.93, "shear": -0.06},
}
SLAB_ANGLES = (2.5, -1.5)
ALLEN_ORIENTATION = {
    "s149.jpg": {"flip": True, "rotation_deg": 0},
    "s226.jpg": {"flip": False, "rotation_deg": 180},
    "s377.jpg": {"flip": False, "rotation_deg": 90},
}
ALLEN_PARAMETERS = {
    "s077.jpg": {"shift_mm": (0.1, 0.0), "rotate_deg": 3.0, "scale": 1.02, "shear": 0.0},
    "s149.jpg": {"shift_mm": (-0.2, 0.1), "rotate_deg": -4.0, "scale": (0.98, 1.03), "shear": 0.03},
    "s226.jpg": {"shift_mm": (0.0, 0.15), "rotate_deg": 2.0, "scale": 1.0, "shear": -0.02},
    "s301.jpg": {"shift_mm": (0.05, 0.05), "rotate_deg": 0.0, "scale": 0.95, "shear": 0.0},
    "s377.jpg": {"shift_mm": (0.0, -0.1), "rotate_deg": 6.0, "scale": 1.04, "shear": 0.05},
}
ALLEN_ANGLES = (1.0, -2.0)
DEFORMED = {"slab": "s1.png", "allen": "s226.jpg"}
BEND_PX = 1.5
ESCAPES = (8, 4, 2, 1)
LABEL_BYTES = 2
TIFF_SUFFIXES = frozenset({".tif", ".tiff"})
PICTURE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
SLAB_FORMATS = (
    "quicknii",
    "visualign",
    "pynutil",
    "qupath",
    "fiji",
    "napari",
    "dmc_brainmap",
    "viewer",
    "maps",
)
ALLEN_FORMATS = ("quicknii", "visualign", "abba")
PROJECTS = frozenset({"qupath"})
"""The formats whose file opens a project: the folder it is in is read, every file the export
wrote there."""


def bent(section: Any) -> np.ndarray:
    """The section's native map under its placement, pushed sideways along a sine."""
    frame = section
    held = frame.native_xy().copy()
    held[..., 0] += BEND_PX * np.sin(np.linspace(0, np.pi, held.shape[1]))[None, :]
    return held


def place(job: Any, parameters: dict[str, dict[str, Any]], angles: tuple[float, float]) -> None:
    """Write the stack's angles and each section's in-plane affine parameters."""
    names = [section.id for section in job.sections]
    assert job.write(
        [job.section(name).placed_at(job.section(name).position_mm) for name in names],
        angles=angles,
    ).ok
    moved = job.write(
        [
            job.section(name).transform_from(moved_placement(job.section(name), **held))
            for name, held in parameters.items()
        ]
    )
    assert moved.ok and all(row["status"] == "ok" for row in moved.rows), moved


def deform(job: Any, name: str) -> None:
    section = job.section(name)
    written = job.write([section.deformation_from(bent(section), digest=section.digest)])
    assert written.ok and all(row["status"] == "ok" for row in written.rows), written


@contextmanager
def slab() -> Iterator[Any]:
    with slab_job(positions=POSITIONS, orientation=SLAB_ORIENTATION) as job:
        place(job, SLAB_PARAMETERS, SLAB_ANGLES)
        deform(job, DEFORMED["slab"])
        yield job


@contextmanager
def allen() -> Iterator[Any]:
    with allen_job(positions=allen_positions(), orientation=ALLEN_ORIENTATION) as job:
        place(job, ALLEN_PARAMETERS, ALLEN_ANGLES)
        deform(job, DEFORMED["allen"])
        yield job


def sample_points(size: tuple[int, int]) -> np.ndarray:
    width, height = size
    return np.array(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [0.0, height - 1.0],
            [width - 1.0, height - 1.0],
            [width / 3.0, height / 2.0],
            [width * 0.61, height * 0.27],
        ]
    )


def points(job: Any, name: str) -> dict[str, Any]:
    """Where a few points of section *name* go, between its frames and the atlas."""
    section = job.section(name)
    on_fit = sample_points(section.fixed_size)
    on_file = section.transform_points(on_fit, src="fixed", dst="file")
    atlas_um = section.transform_points(on_fit, src="fixed", dst="atlas_um")
    inside = np.isfinite(atlas_um).all(axis=1)
    return {
        "fit_to_native": section.transform_points(on_fit, src="fixed", dst="native"),
        "fit_to_file": on_file,
        "fit_to_atlas_um": atlas_um,
        "file_to_atlas_um": section.transform_points(on_file, src="file", dst="atlas_um"),
        "atlas_um_to_fit": section.transform_points(atlas_um[inside], src="atlas_um", dst="fixed"),
        "fit_to_native_matrix": section.fixed_to_moving,
    }


def readable(path: Path, folder: str, files: frozenset[Path]) -> Any:
    """An export as JSON values: a folder as its files that the export wrote (*files*), by
    their paths inside it (a zarr array's chunks as the array's values, :func:`image_facts`),
    a zip as its members, any other file as :func:`readable_file` reads
    it; the folder the job was made in as ``<root>`` (however many times its backslashes were
    escaped)."""
    if path.is_dir():
        held = [file for file in sorted(path.rglob("*")) if wrote(file, files)]
        found = {
            file.relative_to(path).as_posix(): readable(file, folder, files)
            for file in held
            if "." in file.name
        }
        arrays = {
            file.parent.relative_to(path).as_posix(): image_facts(
                np.asarray(zarr.open_array(file.parent, mode="r"))
            )
            for file in held
            if file.name == ".zarray"
        }
        return found | arrays
    data = path.read_bytes()
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return {
                member: readable_file(member, archive.read(member), folder)
                for member in sorted(archive.namelist())
            }
    return readable_file(path.name, data, folder)


def wrote(file: Path, files: frozenset[Path]) -> bool:
    """Whether *file* is one of *files*, or in a folder of them."""
    return file.is_file() and any(file.is_relative_to(held) for held in files)


def image_facts(values: np.ndarray) -> dict[str, Any]:
    """What the guard holds of an image: its shape, its type and, for a label image (integers
    of two bytes or more), the label ids in it."""
    facts: dict[str, Any] = {"shape": list(values.shape), "dtype": str(values.dtype)}
    if values.dtype.kind in "iu" and values.dtype.itemsize >= LABEL_BYTES:
        facts["ids"] = np.unique(values).tolist()
    return facts


def roi_facts(data: bytes) -> dict[str, Any]:
    """What the guard holds of an ImageJ ROI: its name, its number of points and its bounds."""
    roi = ImagejRoi.frombytes(data)
    rings = roi.coordinates(multi=True)
    return {
        "name": roi.name,
        "points": sum(len(ring) for ring in rings),
        "bounds": [roi.left, roi.top, roi.right, roi.bottom],
    }


def readable_file(name: str, data: bytes, folder: str) -> Any:
    """One file as JSON values, by its name: an image as :func:`image_facts`, an ROI as
    :func:`roi_facts`, JSON as itself and any other text as its lines."""
    suffix = Path(name).suffix.lower()
    if suffix in TIFF_SUFFIXES:
        return image_facts(tifffile.imread(io.BytesIO(data)))
    if suffix in PICTURE_SUFFIXES:
        return image_facts(np.asarray(Image.open(io.BytesIO(data))))
    if suffix == ".roi":
        return roi_facts(data)
    text = data.decode("utf-8")
    for uri in {Path(folder).as_uri(), Path(folder).resolve().as_uri()}:
        text = text.replace(uri, "file://<root>")
    spellings = [folder.replace("\\", "\\" * times) for times in ESCAPES]
    for spelled in sorted({*spellings, folder.replace("\\", "/")}, key=len, reverse=True):
        text = text.replace(spelled, "<root>")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text.splitlines()


def exports(job: Any, formats: tuple[str, ...]) -> dict[str, Any]:
    root = str(Path(job.folder).parents[1])
    found: dict[str, Any] = {}
    for name in formats:
        written = job.export(name)
        files = frozenset(Path(path) for path in written.files)
        opened = Path(written.path)
        found[name] = readable(opened.parent if name in PROJECTS else opened, root, files)
    job.export("registration")
    registration = Path(job.folder, "registration.json")
    found["registration"] = readable(registration, root, frozenset({registration}))
    return found


def observed(job: Any, formats: tuple[str, ...]) -> dict[str, Any]:
    names = [section.id for section in job.sections]
    return {
        "points": {name: points(job, name) for name in names},
        "exports": exports(job, formats),
    }


def plain(value: Any) -> Any:
    """*value* with its arrays as lists, for JSON."""
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, dict):
        return {str(key): plain(held) for key, held in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(held) for held in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def differences(found: Any, expected: Any, where: str = "") -> list[str]:
    """Where *found* is not *expected*: numbers beyond :data:`TOLERANCE`
    (relative to their size), anything else unequal."""
    if isinstance(expected, dict):
        if not isinstance(found, dict) or set(found) != set(expected):
            return [f"{where}: keys {sorted(found) if isinstance(found, dict) else found}"]
        return [
            miss
            for key in expected
            for miss in differences(found[key], expected[key], f"{where}/{key}")
        ]
    if isinstance(expected, list):
        if not isinstance(found, list) or len(found) != len(expected):
            return [f"{where}: length"]
        return [
            miss
            for k, (one, other) in enumerate(zip(found, expected, strict=True))
            for miss in differences(one, other, f"{where}[{k}]")
        ]
    if (
        isinstance(expected, float)
        and isinstance(found, (int, float))
        and not isinstance(found, bool)
    ):
        if np.isnan(expected) and np.isnan(found):
            return []
        if abs(found - expected) <= TOLERANCE * max(1.0, abs(expected)):
            return []
        return [f"{where}: {found!r} != {expected!r}"]
    return [] if found == expected else [f"{where}: {found!r} != {expected!r}"]


DIGEST_KEYS = frozenset({"record", "key", "parameters_digest", "digest", "deformation_record"})
BUILD_KEYS = frozenset({"aligner", "written_by"})
TIME_KEYS = frozenset({"created", "createTimestamp", "modifyTimestamp"})


def comparable(value: Any) -> Any:
    """*value* with the JSON written inside its strings read as JSON (ABBA
    keeps transforms as text), less the build that wrote it
    (``registration.json``'s ``source``: version and commit, and the version stamps
    of the exports, ``BUILD_KEYS``), the times it wrote them (``TIME_KEYS``) and the content
    hashes that name records (``DIGEST_KEYS``): a hash of float data differs
    between platforms whose last bits differ, though every number compared
    agrees to 1e-9."""
    if isinstance(value, dict):
        return {
            key: comparable(held)
            for key, held in value.items()
            if not (key == "source" and isinstance(held, dict) and "commit" in held)
            and key not in DIGEST_KEYS
            and key not in BUILD_KEYS
            and key not in TIME_KEYS
        }
    if isinstance(value, list):
        return [comparable(held) for held in value]
    if isinstance(value, str) and value.startswith(("{", "[")):
        try:
            return comparable(json.loads(value))
        except json.JSONDecodeError:
            return value
    return value


def golden() -> dict[str, Any]:
    return json.loads(gzip.decompress(GOLDEN.read_bytes()))


def entry(which: str) -> dict[str, Any]:
    """What the guard holds of the job *which* (``slab`` or ``allen``), as the code at hand
    makes it."""
    if which == "slab":
        with slab() as job:
            return plain(observed(job, SLAB_FORMATS))
    assert plates()
    with allen() as job:
        return plain(observed(job, ALLEN_FORMATS))


def record(which: str, found: dict[str, Any], commit: str) -> None:
    """Write *found* as the guard's entry for *which*, made by the code of *commit*."""
    held = golden()
    held[which] = found
    held.setdefault("made_by", {})[which] = commit
    GOLDEN.write_bytes(gzip.compress(json.dumps(held).encode("utf-8"), mtime=0))


def checked(which: str) -> list[str]:
    """Where the code at hand puts *which*'s sections apart from the guard; with
    ``LANGSLICE_RECORD_GUARD`` set to a commit, the entry is written first."""
    found = entry(which)
    commit = os.environ.get(RECORD_FLAG, "")
    if commit:
        record(which, found, commit)
    held = golden()
    assert len(held["made_by"][which]) == 40
    return differences(comparable(found), comparable(held[which]))


def test_the_slab_job_sits_where_it_sat() -> None:
    assert checked("slab") == []
