"""Several fits of the same sections side by side, then the one chosen written.

``python -m langslice.examples.candidate_sheet JOB a.npz b.npz [--sections s01]`` (files that
``registrations.save`` wrote) prints the paths of sheets of one row per section and one column
per file, nothing written; ``--write b.npz --sections s01 s04`` writes that file's registrations
of those sections and prints the write's rows."""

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
    """Saved sheets of the sections *parts* names (all a candidate holds when none), one row per
    section and one column per candidate (a name to registrations); a section a candidate lacks
    is drawn as it stands."""
    held: dict[str, dict[str, Registration]] = {
        name: {item.id: item for item in made} for name, made in candidates.items()
    }
    tiles: list[Picture] = []
    labels: list[str] = []
    for section in chosen(job, parts):
        if not any(section.name in by_id for by_id in held.values()):
            continue
        for name, by_id in held.items():
            registration = by_id.get(section.name)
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
            columns=len(held),
            per_sheet=len(held) * rows_per_sheet,
        )
    )


def write_chosen(job: JobHandle, candidates: Registrations, parts: Sequence[str]) -> WriteResult:
    """Write *candidates*' registrations of the sections *parts* names (all when none)."""
    names = {section.name for section in chosen(job, parts)}
    return job.write([item for item in candidates if item.id in names])


def main(argv: Sequence[str] | None = None) -> None:
    """Print the sheets' paths, or the written rows."""
    parser = argparse.ArgumentParser(description="Fits side by side, then the chosen written.")
    parser.add_argument("job", help="the job folder")
    parser.add_argument("files", nargs="*", help="files registrations.save wrote")
    parser.add_argument("--sections", nargs="*", default=[], help="parts of filenames")
    parser.add_argument("--write", default=None, help="the file whose registrations to write")
    parser.add_argument("--rows-per-sheet", type=int, default=4)
    args = parser.parse_args(argv)
    job = langslice.open_job(args.job)
    if args.write is not None:
        done = write_chosen(job, Registrations.load(args.write, job), args.sections)
        sys.stdout.write(f"{done.reply()}\n")
        return
    candidates = {Path(file).stem: Registrations.load(file, job) for file in args.files}
    sheets = candidate_sheets(job, candidates, args.sections, rows_per_sheet=args.rows_per_sheet)
    sys.stdout.write("".join(f"{sheet.path}\n" for sheet in sheets))


if __name__ == "__main__":
    main()
