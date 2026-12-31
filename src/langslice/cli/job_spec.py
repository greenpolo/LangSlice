"""The job spec every command that opens a stack makes from the job flags."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from langslice.job.settings.flags import values_from_args

if TYPE_CHECKING:
    from langslice.job.settings.spec import JobSpec


def build_job_spec(
    args: argparse.Namespace,
    image_folder: str,
    *,
    atlas_loader: Callable[[str], Any] | None = None,
    emit: Callable[[str], None] | None = None,
) -> tuple[JobSpec, dict[str, Any] | None]:
    """The spec the job flags give every command that opens a stack, ``--registration`` imported.

    Returns its report (None without one). ``ValueError`` for flags that cannot be combined, an
    unreadable or ambiguous registration, or one that places no section."""
    spec = spec_from_args(args, image_folder)
    registration = getattr(args, "registration", None)
    if not registration:
        return spec, None
    from langslice.verbs.jobs import with_registration

    return with_registration(spec, registration, atlas_loader=atlas_loader, emit=emit)


def spec_from_args(args: argparse.Namespace, image_folder: str) -> JobSpec:
    """The spec the parsed job flags give, ``--registration`` not yet imported."""
    from langslice.cli.converting import ConvertingLines
    from langslice.job.settings.spec import JobSpec

    registration = bool(getattr(args, "registration", None))
    return JobSpec.make(
        image_folder,
        registration=registration,
        progress=ConvertingLines(),
        **values_from_args(args),
    )
