"""Where every section sits is the same as it was before the placement types were merged.

``tests/data/placement_guard.json.gz`` (gzipped JSON) holds, for every section of two jobs (the
job on the Allen slab and the six Allen plates, flipped, turned, cut at angles,
moved in plane with shear and one deformed), the matrices that said where a
section sits and the points and exports that follow from them, as the code
made them before its placement holders were merged into one
(:class:`langslice.core.geometry.placement.Placement`). The test makes them
again from the one placement and asks for equality: matrices and points to
1e-9, exports number for number (the folder the job was made in read
as ``<root>``). Regenerating the file is not a fix for a failure here.

The file's ``made_by`` names the commit each entry was made by (both d036e582, the last code
before the merge; the slab entry from a source archive of it with the slab job's files laid in,
checked equal to the file). :func:`record` writes an entry: the tests call it when
``LANGSLICE_RECORD_GUARD`` holds the commit of the code they run on, and only that code may
make the file.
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

from langslice.core.geometry.affine import IDENTITY_PARAMS
from langslice.core.maps.section_maps import section_frame
from langslice.core.stack.record_store import fit_grid
from langslice.verbs.handle import opened_behind
from tests.allen_plates import allen_job, allen_positions, plates
from tests.slab_job import POSITIONS, slab_job

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "placement_guard.json.gz"
RECORD_FLAG = "LANGSLICE_RECORD_GUARD"
TOLERANCE = 1e-9
OTHER_LONG_EDGE = 1000
SLAB_ORIENTATION = {
    "s0.png": {"flip": True, "rotation_deg": 0},
    "s1.png": {"flip": False, "rotation_deg": 90},
    "s2.png": {"flip": True, "rotation_deg": 270},
}
SLAB_KNOBS = {
    "s0.png": {"shift_mm": (0.05, -0.03), "rotate_deg": 7.0, "scale": (1.05, 0.97), "shear": 0.04},
    "s1.png": {"shift_mm": (-0.02, 0.04), "rotate_deg": -11.0, "scale": 0.93, "shear": -0.06},
}
SLAB_ANGLES = (2.5, -1.5)
ALLEN_ORIENTATION = {
    "s149.jpg": {"flip": True, "rotation_deg": 0},
    "s226.jpg": {"flip": False, "rotation_deg": 180},
    "s377.jpg": {"flip": False, "rotation_deg": 90},
}
ALLEN_KNOBS = {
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


def bent(section: Any) -> np.ndarray:
    """The section's native map under its placement, pushed sideways along a sine."""
    frame = section.frame()
    held = frame.native_xy().copy()
    held[..., 0] += BEND_PX * np.sin(np.linspace(0, np.pi, held.shape[1]))[None, :]
    return held


def place(job: Any, knobs: dict[str, dict[str, Any]], angles: tuple[float, float]) -> None:
    """Write the stack's angles and each section's in-plane knobs."""
    names = [section.id for section in job.sections]
    assert job.write(
        [job.section(name).placed_at(job.section(name).position_mm) for name in names],
        angles=angles,
    ).ok
    moved = job.write(
        [job.section(name).adjusted(start="identity", **held) for name, held in knobs.items()]
    )
    assert moved.ok and all(row["status"] == "ok" for row in moved.rows), moved


def deform(job: Any, name: str) -> None:
    section = job.section(name)
    written = job.write([section.deformation_from(bent(section), digest=section.frame().digest)])
    assert written.ok and all(row["status"] == "ok" for row in written.rows), written


@contextmanager
def slab() -> Iterator[Any]:
    with slab_job(positions=POSITIONS, orientation=SLAB_ORIENTATION) as job:
        place(job, SLAB_KNOBS, SLAB_ANGLES)
        deform(job, DEFORMED["slab"])
        yield job


@contextmanager
def allen() -> Iterator[Any]:
    with allen_job(positions=allen_positions(), orientation=ALLEN_ORIENTATION) as job:
        place(job, ALLEN_KNOBS, ALLEN_ANGLES)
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


def matrices(job: Any, name: str) -> dict[str, Any]:
    """The matrices that said where section *name* sits, by the name each
    had, each made from the one placement on its grid."""
    behind = opened_behind(job).job
    state, workspace = behind.state, behind.workspace
    record = state.by_id(name)
    frame = section_frame(state, workspace, record)
    params = None if record.transform is not None else list(IDENTITY_PARAMS)
    grid = fit_grid(state, workspace, record, params=params)
    other = fit_grid(state, workspace, record, params=params, long_edge=OTHER_LONG_EDGE)
    fit = job.section(name).frame()
    placed = None if fit.placement is None else np.linalg.inv(fit.fit_to_native(fit.placement))
    return {
        "section_frame.atlas_to_fit": frame.placement.plane_to_pixels(frame.fit_mm_per_px),
        "section_frame.mm_to_native": frame.placement.section_to_plane.matrix,
        "section_frame.fit_mm_per_px": frame.fit_mm_per_px,
        "fit_grid.atlas_to_section": grid.placement.plane_to_pixels(grid.mm_per_px),
        "fit_grid.section_mm_per_px": grid.mm_per_px,
        "other_grid.atlas_to_slice": other.placement.plane_to_pixels(other.mm_per_px),
        "other_grid.section_um_per_px": other.handoff["section_um_per_px"],
        "fit_frame.atlas_to_section": np.linalg.inv(fit.fit_to_native(fit.identity)),
        "fit_frame.placed_atlas_to_section": placed,
    }


def points(job: Any, name: str) -> dict[str, Any]:
    """Where a few points of section *name* go, between its frames and the atlas."""
    section = job.section(name)
    on_fit = sample_points(section.fit_size)
    on_file = section.map_points(on_fit, src="fit", dst="file")
    atlas_um = section.map_points(on_fit, src="fit", dst="atlas_um")
    inside = np.isfinite(atlas_um).all(axis=1)
    return {
        "fit_to_native": section.map_points(on_fit, src="fit", dst="native"),
        "fit_to_file": on_file,
        "fit_to_atlas_um": atlas_um,
        "file_to_atlas_um": section.to_atlas_um(on_file, grid="file"),
        "atlas_um_to_fit": section.map_points(atlas_um[inside], src="atlas_um", dst="fit"),
        "fit_to_native_matrix": section.fit_to_native,
    }


def readable(path: Path, folder: str) -> Any:
    """An export file as JSON values: a JSON file as itself, a zip as its
    members, any other text as its lines; the folder the job was made in as
    ``<root>`` (however many times its backslashes were escaped)."""
    data = path.read_bytes()
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            return {
                member: readable_text(archive.read(member), folder)
                for member in sorted(archive.namelist())
            }
    return readable_text(data, folder)


def readable_text(data: bytes, folder: str) -> Any:
    text = data.decode("utf-8", errors="replace")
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
        found[name] = readable(Path(written.path), root)
    found["registration"] = readable(Path(job.folder, "registration.json"), root)
    return found


def observed(job: Any, formats: tuple[str, ...]) -> dict[str, Any]:
    names = [section.id for section in job.sections]
    return {
        "matrices": {name: matrices(job, name) for name in names},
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


DIGEST_KEYS = frozenset({"record", "key", "parameters_digest", "digest"})


def comparable(value: Any) -> Any:
    """*value* with the JSON written inside its strings read as JSON (ABBA
    keeps transforms as text), less the build that wrote it
    (``registration.json``'s ``source``: version and commit) and the content
    hashes that name records (``DIGEST_KEYS``): a hash of float data differs
    between platforms whose last bits differ, though every number compared
    agrees to 1e-9."""
    if isinstance(value, dict):
        return {
            key: comparable(held)
            for key, held in value.items()
            if not (key == "source" and isinstance(held, dict) and "commit" in held)
            and key not in DIGEST_KEYS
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
            return plain(observed(job, ("quicknii", "visualign")))
    assert plates()
    with allen() as job:
        return plain(observed(job, ("quicknii", "visualign", "abba")))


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


def test_the_allen_plates_sit_where_they_sat() -> None:
    assert checked("allen") == []
