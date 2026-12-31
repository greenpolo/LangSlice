"""``langslice job FOLDER snapshot | compare | put-back``: the main agent's steps of the
fresh-eyes review (:class:`~langslice.job.project.ProjectReview`).

``snapshot`` saves the brain as it stands before a fix; ``compare`` draws each section the fix
changed as it stands and as the snapshot held it, as A and B in a random order, and prints the
judge's prompt, with the key kept apart for the main agent; ``put-back`` puts the sections the
judge did not prefer back as the snapshot held them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langslice.cli.job.envelope import Artifact, Envelope, JobParser, Ok, failure
from langslice.core.refusal import RefusedError
from langslice.job.changing.put_back import NotPutBack, PutBack
from langslice.job.changing.put_back import put_back as put_sections_back
from langslice.job.looking.compare import blind_pairs, save_snapshot
from langslice.verbs.prompt import judge_prompt

if TYPE_CHECKING:
    from collections.abc import Callable

    from langslice.verbs.handle import JobHandle


def snapshot(handle: JobHandle, rest: list[str]) -> Envelope:
    """``snapshot``: the brain as it stands, saved to a file in ``scratch/review/``."""
    JobParser(prog="langslice job FOLDER snapshot", add_help=False).parse_args(rest)
    path = save_snapshot(handle.job)
    return Ok(result={"snapshot": str(path)})


def compare(handle: JobHandle, rest: list[str]) -> Envelope:
    """``compare SNAPSHOT``: the blind pairs of the sections changed since *SNAPSHOT*."""
    parser = JobParser(prog="langslice job FOLDER compare", add_help=False)
    parser.add_argument("snapshot")
    args = parser.parse_args(rest)
    compared = blind_pairs(handle.job, handle.workspace, args.snapshot)
    pairs = [{"section": p.section, "A": str(p.a), "B": str(p.b)} for p in compared.pairs]
    result: dict[str, Any] = {
        "pairs": pairs,
        "judge": judge_prompt([(p.section, p.a, p.b) for p in compared.pairs])
        if compared.pairs
        else "",
        "key": {p.section: p.now for p in compared.pairs},
        "unchanged": compared.same,
    }
    warnings = [f"{section}: not drawn: {why}" for section, why in compared.failed.items()]
    artifacts = tuple(Artifact(str(path), "picture") for p in compared.pairs for path in (p.a, p.b))
    if not compared.pairs:
        warnings.append("No section changed since the snapshot: there is nothing to compare.")
    return Ok(result=result, artifacts=artifacts, warnings=tuple(warnings))


def put_back(handle: JobHandle, rest: list[str]) -> Envelope:
    """``put-back SNAPSHOT SECTION ...``: those sections as the snapshot held them, one write."""
    parser = JobParser(prog="langslice job FOLDER put-back", add_help=False)
    parser.add_argument("snapshot")
    parser.add_argument("sections", nargs="+")
    args = parser.parse_args(rest)
    rows: list[dict[str, object]] = []
    warnings: list[str] = []
    for row in put_sections_back(handle.job, args.snapshot, args.sections):
        match row:
            case PutBack(id=section, unchanged=False):
                rows.append({"id": section, "status": "ok"})
            case PutBack(id=section):
                rows.append({"id": section, "status": "ok", "unchanged": True})
            case NotPutBack(id=section, refusal=refusal):
                rows.append(refusal.payload(section_id=section))
                warnings.append(f"{section}: {refusal.message}")
    return Ok(result={"results": rows}, warnings=tuple(warnings))


COMMANDS: dict[str, Callable[[JobHandle, list[str]], Envelope]] = {
    "snapshot": snapshot,
    "compare": compare,
    "put_back": put_back,
}


def run(handle: JobHandle, name: str, rest: list[str]) -> Envelope:
    """Run review command *name* on *handle*; a refusal as the envelope's error."""
    try:
        return COMMANDS[name](handle, rest)
    except RefusedError as refusal:
        facts = {k: v for k, v in refusal.facts.items() if k != "message"}
        return failure(refusal.message, result=facts or None)
