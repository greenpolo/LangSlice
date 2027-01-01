"""``langslice.engines.deepslice``: DeepSlice (Carey et al. 2023, Nat Commun) through the
``deepslice`` package (1.3.1), a dependency of LangSlice."""

from __future__ import annotations

import contextlib
import fnmatch
import functools
import hashlib
import io
import os
import shutil
import statistics
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from langslice.core.atlas.planes import SlicePlane
from langslice.core.failures import ENGINE_FAILURES
from langslice.core.plain import plain_numbers
from langslice.core.refusal import RefusedError
from langslice.core.stack.affine import StoredAffine
from langslice.engines.registration import sections_of
from langslice.job.imports.readers import RegistrationEntry, RegistrationFile
from langslice.job.registration import (
    SCRIPT_KIND,
    AffineFit,
    Failed,
    Registration,
    Registrations,
)
from langslice.runtime import executor
from langslice.runtime.files import scratch_folder
from langslice.runtime.slots import gpu_turn

if TYPE_CHECKING:
    from langslice.job.imports.placements import ImportResult
    from langslice.job.section import Reach, Section

ATLASES = ("allen_mouse_*um", "ccfv3augmented_mouse_25um")
"""The atlases DeepSlice's networks were trained on (name patterns), cut coronally."""
TARGET = "ABA_Mouse_CCFv3_2017_25um.cutlas"
NOTE = "DeepSlice in-plane fit"
WEIGHTS = (
    (
        "xception_weights_tf_dim_ordering_tf_kernels.h5",
        "c5bf1c05b020c4177164039b854c3ef92b16b73384734647c1f0ad5cf79f6975",
    ),
    ("Allen_Mixed_Best.h5", "da34a5bca0245314a68daff30c1446758c0851b21370ef9797d5288018b08717"),
    (
        "Synthetic_data_final.hdf5",
        "b85b7325158d117b2ac7559495c0b50dfcf3545aa29281a345f9ef1e33542e42",
    ),
)
"""DeepSlice's mouse weight files and their SHA-256s, as its metadata names them."""
DOWNLOAD_TIMEOUT_S = 600
ANCHORING = ("ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz")


@dataclass(frozen=True)
class Anchored:
    """One section's QuickNII anchoring after DeepSlice's pipeline, *nr* its final number."""

    id: str
    nr: int
    width: int
    height: int
    anchoring: tuple[float, ...]


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(name: str, sha256: str, path: Path, *, timeout_s: float) -> None:
    """Fetch DeepSlice's weight file *name* to *path* once, checked against *sha256* before it
    is renamed into place (DeepSlice's own download keeps whatever the server answers).
    ``ValueError`` for another digest, ``OSError`` when it cannot be fetched or written."""
    if path.is_file() and _sha256(path) == sha256:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        opened: IO[bytes] = urllib.request.urlopen(
            f"https://data-proxy.ebrains.eu/api/v1/buckets/deepslice/weights/{name}",
            timeout=timeout_s,
        )
        with opened as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
    except OSError:
        partial.unlink(missing_ok=True)
        raise
    fetched = _sha256(partial)
    if fetched != sha256:
        partial.unlink()
        raise ValueError(f"the weight file {name} fetched has SHA-256 {fetched}, not {sha256}")
    partial.replace(path)


def fetched_weights() -> None:
    """DeepSlice's weight files where it reads them, each fetched once and checked; else refused."""
    from DeepSlice.metadata import metadata_loader

    folder = Path(metadata_loader.__file__).parent / "weights"
    try:
        for name, digest in WEIGHTS:
            fetch(name, digest, folder / name, timeout_s=DOWNLOAD_TIMEOUT_S)
    except (OSError, ValueError) as error:
        raise RefusedError(
            f"DeepSlice cannot run here: its weights could not be fetched into {folder} "
            f"({error}). Use another method, or ask the user to install it."
        ) from error


def bad_pattern(index: int) -> str:
    """The one file name pattern of the *index*-th image, as DeepSlice names a bad section."""
    return f"image{index:05d}_"


def run_deepslice(
    images: Sequence[tuple[str, Path]],
    *,
    numbered: bool,
    bad_sections: Sequence[str],
    interval_um: float | None,
    ensemble: bool,
) -> list[Anchored]:
    """DeepSlice on *images* (section id, file) here: ordered by the names' index when
    *numbered*, *bad_sections* out of the vote; refused for a failure of DeepSlice or torch."""
    from DeepSlice.neural_network.neural_network import get_device

    sections = {path.name: section for section, path in images}
    bad = [bad_pattern(k) for k, (section, _) in enumerate(images) if section in bad_sections]
    with contextlib.redirect_stdout(io.StringIO()), gpu_turn(get_device()):
        try:
            rows = _predictions(
                [path for _, path in images],
                numbered=numbered,
                bad=bad,
                interval_um=interval_um,
                ensemble=ensemble,
            )
        except ENGINE_FAILURES as error:
            raise RefusedError(f"DeepSlice: {type(error).__name__}: {error}") from error
    return [
        Anchored(
            id=sections[str(row["Filenames"])],
            nr=int(row["nr"]) if numbered else number,
            width=int(row["width"]),
            height=int(row["height"]),
            anchoring=tuple(float(row[key]) for key in ANCHORING),
        )
        for number, row in enumerate(rows, start=1)
    ]


def _predictions(
    paths: list[Path],
    *,
    numbered: bool,
    bad: list[str],
    interval_um: float | None,
    ensemble: bool,
) -> list[dict[str, Any]]:
    """DeepSlice's final table for the images at *paths*, a row a section."""
    from DeepSlice import DSModel

    model: Any = DSModel("mouse")
    model.predict(
        image_list=[str(path) for path in paths], ensemble=ensemble, section_numbers=numbered
    )
    if bad:
        model.set_bad_sections(bad_sections=bad)
    model.propagate_angles()
    if numbered and interval_um is not None:
        model.enforce_index_spacing(section_thickness=float(interval_um))
    elif numbered:
        model.enforce_index_spacing()
    return model.predictions.to_dict("records")


def _placements(
    reach: Reach, read: RegistrationFile, names: list[str], planes: dict[str, SlicePlane]
) -> ImportResult:
    """DeepSlice's anchorings as placements of *names*, at the file's planes or *planes*."""
    from langslice.job.imports.placements import import_placements

    reach.run.job.sync()
    return import_placements(
        read,
        reach.run.workspace,
        section_ids=names,
        orientations={r.id: (r.rotation_deg, r.flip) for r in reach.run.state.slices},
        planes={name: (p.position_mm, p.pitch_deg, p.yaw_deg) for name, p in planes.items()},
        registered_on="oriented",
        width_mapped=True,
    )


def _checked(
    reach: Reach,
    held: Sequence[Section],
    order: Sequence[str],
    bad_sections: Sequence[str] | None,
) -> tuple[list[str], list[str], list[str]]:
    """The sections run, the order asked and the bad sections; refused for an atlas or plane
    DeepSlice does not know, or an order or bad section that does not fit the sections run."""
    atlas, plane = reach.run.spec.atlas, str(reach.run.spec.plane)
    if plane != "coronal" or not any(fnmatch.fnmatchcase(atlas, name) for name in ATLASES):
        raise RefusedError(
            f"DeepSlice knows the Allen mouse atlas ({', '.join(ATLASES)}) cut coronally; "
            f"this job is {atlas}, {plane or 'no plane'}"
        )
    run = [section.id for section in held]
    ordered = [reach.section(name).id for name in order]
    if len(set(run)) != len(run):
        raise RefusedError("a section is named twice in sections")
    if ordered and (len(set(ordered)) != len(ordered) or set(ordered) != set(run)):
        raise RefusedError("order must list every section run exactly once, anterior to posterior")
    if ordered and len(run) < 2:
        raise RefusedError("order needs at least two sections")
    if bad_sections is None:
        bad = [section.id for section in held if section.damaged_regions]
    else:
        bad = [reach.section(name).id for name in bad_sections]
        outside = [section for section in bad if section not in run]
        if outside:
            raise RefusedError(f"bad_sections names sections that are not run: {outside}")
    if len(set(bad)) >= len(run):
        raise RefusedError(
            "every section is a bad section; DeepSlice needs at least one section to vote"
        )
    return run, ordered, bad


def _answers(
    reach: Reach,
    run: list[str],
    *,
    ordered: list[str],
    bad: list[str],
    ensemble: bool,
    long_edge: int,
) -> list[Anchored]:
    """DeepSlice's anchorings of the sections *run*, drawn at *long_edge*, in another process."""
    from langslice.core.sections.images import FileColours, render_slice

    interval = reach.run.spec.position.interval_um
    fetched_weights()
    rank = {section: k + 1 for k, section in enumerate(ordered)}
    with scratch_folder("langslice-deepslice-") as folder:
        images: list[tuple[str, Path]] = []
        for k, section in enumerate(run):
            number = rank.get(section)
            path = Path(folder) / f"{bad_pattern(k)}{f's{number}' if number else ''}.png"
            record, look = reach.record(section), FileColours()
            render_slice(reach.run.workspace, record, long_edge=long_edge, look=look).save(path)
            images.append((section, path))
        task = functools.partial(
            run_deepslice,
            images,
            numbered=bool(ordered),
            bad_sections=tuple(bad),
            interval_um=-float(interval) if ordered and interval else None,
            ensemble=ensemble,
        )
        return executor.run(task, cost=executor.Cost(cpu=0))


def _registrations(reach: Reach, answers: list[Anchored]) -> Registrations:
    """DeepSlice's *answers* as registrations at its planes, the stack's median angles."""
    read = RegistrationFile(
        path="deepslice",
        format="quicknii-json",
        target=TARGET,
        aligner=None,
        entries=[RegistrationEntry(a.id, a.nr, (a.width, a.height), a.anchoring) for a in answers],
    )
    found = _placements(reach, read, [answer.id for answer in answers], {})
    placed = {one.section_id: one.placement.plane for one in found.placements}
    rows = sorted(placed.items(), key=lambda row: (round(row[1].position_mm, 4), row[0]))
    made: list[Registration] = []
    if rows:
        pitch = statistics.median(round(plane.pitch_deg, 3) for _, plane in rows)
        yaw = statistics.median(round(plane.yaw_deg, 3) for _, plane in rows)
        planes = {name: SlicePlane(round(plane.position_mm, 4), pitch, yaw) for name, plane in rows}
        at = _placements(reach, read, list(planes), planes)
        placements = {one.section_id: one.placement for one in at.placements}
        for name, plane in planes.items():
            one: Registration = reach.section(name).placed_at(plane.position_mm)
            if name in placements:
                transform = StoredAffine(
                    kind=SCRIPT_KIND,
                    fraction_to_plane_mm=placements[name].fraction_to_plane_mm,
                    physical=placements[name].physical,
                    note=NOTE,
                )
                one = AffineFit(name, one.digest, reach, transform)
            made.append(one.at(position_mm=plane.position_mm, angles=plane.angles))
    failed: list[Failed] = []
    for answer in sorted(answers, key=lambda answer: answer.id):
        why = found.refused.get(answer.id) or "not placed by the registration reader"
        if answer.id not in placed:
            refusal = RefusedError(f"DeepSlice placed {answer.id} nowhere: {why}")
            failed.append(Failed(answer.id, None, None, refusal))
    return Registrations(made, failed)


@plain_numbers
def deepslice(
    sections: Section | Sequence[Section],
    *,
    order: Sequence[str] = (),
    bad_sections: Sequence[str] | None = None,
    ensemble: bool = True,
    long_edge: int = 3072,
) -> Registrations:
    """DeepSlice's answer for *sections* in one run, as registrations not written, each at
    DeepSlice's plane (its position, the stack's voted angles) with the in-plane transform read
    there; a section placed nowhere is in ``.failed``. The arguments are in ``ENGINES.md``.
    """
    held = sections_of(sections)
    reach = held[0].reach
    run, ordered, bad = _checked(reach, held, order, bad_sections)
    answers = _answers(reach, run, ordered=ordered, bad=bad, ensemble=ensemble, long_edge=long_edge)
    return _registrations(reach, answers)
