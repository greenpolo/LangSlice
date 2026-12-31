"""Every section's overlay, in stack order, on contact sheets saved as the job's pictures.

``python -m langslice.examples.contact_sheet JOB [--sections s01 s02] [--per-sheet 12]``
prints each sheet's path. A tile is ``section.overlay`` as the section stands, labelled with its
filename and position; open a sheet and ``zoom`` on a tile to see it at full detail.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

import langslice

if TYPE_CHECKING:
    from langslice.core.pictures.picture import Picture
    from langslice.job.section import Section
    from langslice.verbs.handle import JobHandle


def chosen(job: JobHandle, parts: Sequence[str]) -> list[Section]:
    """The job's sections whose filename holds any of *parts* (every section when none), in
    order of position."""
    sections = sorted(job.sections, key=lambda section: section.position_mm)
    return [s for s in sections if not parts or any(part in s.name for part in parts)]


def contact_sheets(
    job: JobHandle, parts: Sequence[str] = (), *, per_sheet: int = 12, resolution: int = 600
) -> list[Picture]:
    """The overlays of the sections *parts* names, *per_sheet* to a sheet, each drawn at
    *resolution* pixels on its long edge; the sheets saved and returned."""
    sections = chosen(job, parts)
    tiles = [section.overlay(resolution=resolution) for section in sections]
    labels = [f"{section.name} {section.position_mm:.2f} mm" for section in sections]
    return job.pictures.show(job.pictures.sheets(tiles, labels=labels, per_sheet=per_sheet))


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and print each saved sheet's path."""
    parser = argparse.ArgumentParser(description="Every section's overlay on contact sheets.")
    parser.add_argument("job", help="the job folder")
    parser.add_argument("--sections", nargs="*", default=[], help="parts of filenames")
    parser.add_argument("--per-sheet", type=int, default=12)
    parser.add_argument("--resolution", type=int, default=600)
    args = parser.parse_args(argv)
    job = langslice.open_job(args.job)
    for sheet in contact_sheets(
        job, args.sections, per_sheet=args.per_sheet, resolution=args.resolution
    ):
        sys.stdout.write(f"{sheet.path}\n")


if __name__ == "__main__":
    main()
