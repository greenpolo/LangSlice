"""Several fits of the same sections side by side, then the one chosen written.

A fit's registrations are kept in a file with ``registrations.save(path)``. With several such
files, ``python -m langslice.examples.candidate_sheet JOB a.npz b.npz [--sections s01]`` saves
sheets with one row per section and one column per file (each tile that file's registration
drawn, not written) and prints their paths. ``--write b.npz --sections s01 s04`` then writes
file ``b.npz``'s registrations of those sections and prints the write's rows.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import langslice
from langslice import Registrations

from .contact_sheet import chosen

if TYPE_CHECKING:
    from langslice.core.pictures.picture import Picture
    from langslice.job.registration import Registration
    from langslice.job.writes import WriteResult
    from langslice.verbs.handle import JobHandle


def candidate_sheets(
    job: JobHandle,
    candidates: dict[str, Registrations],
    parts: Sequence[str] = (),
    *,
    rows_per_sheet: int = 4,
    resolution: int = 500,
) -> list[Picture]:
    """Sheets of each section *parts* names (every section a candidate holds when none) drawn
    by every candidate in *candidates* (a name to registrations), one row per section and one
    column per candidate, an empty tile where a candidate has none; saved and returned."""
    columns = list(candidates)
    tiles: list[Picture] = []
    labels: list[str] = []
    for section in chosen(job, parts):
        held: dict[str, dict[str, Registration]] = {
            name: {item.id: item for item in made} for name, made in candidates.items()
        }
        if not any(section.name in by_id for by_id in held.values()):
            continue
        for name in columns:
            registration = held[name].get(section.name)
            if registration is None:
                tiles.append(section.overlay(resolution=resolution))
                labels.append(f"{section.name}: none in {name} (as it stands)")
            else:
                tiles.append(registration.picture(resolution=resolution))
                labels.append(f"{section.name}: {name}")
    return job.pictures.show(
        job.pictures.sheets(
            tiles,
            labels=labels,
            columns=len(columns),
            per_sheet=len(columns) * rows_per_sheet,
        )
    )


def write_chosen(job: JobHandle, candidates: Registrations, parts: Sequence[str]) -> WriteResult:
    """Write the registrations in *candidates* of the sections *parts* names (all of them
    when none); the write's result."""
    names = {section.name for section in chosen(job, parts)}
    return job.write([item for item in candidates if item.id in names])


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line; print the sheets' paths, or the written rows."""
    parser = argparse.ArgumentParser(description="Fits side by side, then the chosen written.")
    parser.add_argument("job", help="the job folder")
    parser.add_argument("files", nargs="*", help="files registrations.save wrote")
    parser.add_argument("--sections", nargs="*", default=[], help="parts of filenames")
    parser.add_argument("--write", default=None, help="the file whose registrations to write")
    parser.add_argument("--rows-per-sheet", type=int, default=4)
    parser.add_argument("--resolution", type=int, default=500)
    args = parser.parse_args(argv)
    job = langslice.open_job(args.job)
    if args.write is not None:
        done = write_chosen(job, Registrations.load(args.write, job), args.sections)
        sys.stdout.write(f"{done.reply()}\n")
        return
    candidates = {Path(file).stem: Registrations.load(file, job) for file in args.files}
    for sheet in candidate_sheets(
        job,
        candidates,
        args.sections,
        rows_per_sheet=args.rows_per_sheet,
        resolution=args.resolution,
    ):
        sys.stdout.write(f"{sheet.path}\n")


if __name__ == "__main__":
    main()
