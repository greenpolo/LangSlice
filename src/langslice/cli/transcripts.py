"""``langslice session-end``: a coding agent's transcript copied into the ``trace/`` of each job
it worked on (the hook the harness plugins run)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import cast

from pydantic import TypeAdapter

_UNQUOTED = r"[^\s\"';|&]+" if sys.platform == "win32" else r"[^\s\"'\\;|&]+"
FOLDER_PATTERNS = (
    re.compile(r"""langslice\s+job\s+(?:"([^"]+)"|'([^']+)'|(""" + _UNQUOTED + "))"),
    re.compile(r"""open_job\(\s*(?:r?"([^"]+)"|r?'([^']+)')"""),
    re.compile(r'start_job\(image_folder="([^"<]+)"\)'),
)
START_JOB = re.compile(r"(?:^|__)start_job$")
INLINE_DATA_CHARS = 4096
_BASE64 = re.compile(r"[A-Za-z0-9+/=\s]+")
HOOK_FAILURES = (AttributeError, LookupError, OSError, TypeError, ValueError)
HOOK: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])


HELP = (
    "Copy a coding agent's transcript into the job folders it worked on (the hook the harness "
    "plugins run; reads the hook's JSON on stdin)"
)


def add_parser(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--harness",
        required=True,
        choices=("claude-code", "antigravity"),
        help="The harness whose hook calls this",
    )


def run(args: argparse.Namespace) -> None:
    try:
        hook = HOOK.validate_json(sys.stdin.read() or "{}")
        for folder in session_end(hook, args.harness):
            print(f"langslice: transcript copied to {folder}", file=sys.stderr)
    except HOOK_FAILURES as exc:
        print(f"langslice session-end: {type(exc).__name__}: {exc}", file=sys.stderr)
    print("{}")


def session_end(hook: dict[str, object], harness: str) -> list[Path]:
    """Copy the hook's transcript, inline image data cut, into each job folder it names."""
    from langslice.job.folder.layout import JobLayout

    transcript = transcript_path(hook)
    if transcript is None or not transcript.is_file():
        return []
    text = transcript.read_text(encoding="utf-8", errors="replace")
    session = hook.get("agent_id") or hook.get("conversationId") or hook.get("session_id")
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(session or transcript.stem))[:120] or "session"
    lines = text.splitlines()
    records = [_decoded(line) for line in lines]
    slimmed = "".join(
        (line if record is None else json.dumps(slim(record), ensure_ascii=False)) + "\n"
        for line, record in zip(lines, records, strict=True)
    )
    read = [line if record is None else record for line, record in zip(lines, records, strict=True)]
    copies: list[Path] = []
    for folder in job_folders(read, Path(str(hook.get("cwd") or "."))):
        target = JobLayout(folder).trace_dir / f"{harness}_{name}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(slimmed, encoding="utf-8", newline="\n")
        copies.append(target)
    return copies


def transcript_path(hook: dict[str, object]) -> Path | None:
    """The transcript of the agent whose session ended."""
    named = hook.get("agent_transcript_path") or hook.get("transcriptPath")
    if named:
        return Path(str(named)).expanduser()
    main, agent = hook.get("transcript_path"), hook.get("agent_id")
    if main and agent:
        return Path(str(main)).expanduser().with_suffix("") / "subagents" / f"agent-{agent}.jsonl"
    return Path(str(main)).expanduser() if main else None


def _decoded(line: str) -> object | None:
    try:
        return json.loads(line)
    except ValueError:
        return None


def _nested(value: object) -> Iterator[object]:
    """*value* and every value inside it, depth first; a string holding a JSON object is
    decoded and walked too (a tool call's arguments)."""
    yield value
    if isinstance(value, str) and value.lstrip().startswith("{"):
        decoded = _decoded(value)
        if decoded is not None:
            yield from _nested(decoded)
    elif isinstance(value, dict):
        for item in cast("dict[str, object]", value).values():
            yield from _nested(item)
    elif isinstance(value, list):
        for item in cast("list[object]", value):
            yield from _nested(item)


def job_folders(records: list[object], cwd: Path) -> list[Path]:
    """The job folders a transcript's records (a line that is not JSON as its text) name in
    commands, scripts and ``start_job`` calls, in the order first named."""
    from langslice.job.folder.opening import NoJobError, find

    values = [value for record in records for value in _nested(record)]
    said = "\n".join(value for value in values if isinstance(value, str))
    names = [
        next(group for group in match.groups() if group is not None)
        for pattern in FOLDER_PATTERNS
        for match in pattern.finditer(said)
    ]
    for value in values:
        held = cast("dict[str, object]", value) if isinstance(value, dict) else {}
        if any(isinstance(item, str) and START_JOB.search(item) for item in held.values()):
            for inner in _nested(held):
                if isinstance(inner, dict):
                    named = cast("dict[str, object]", inner).get("image_folder")
                    names += [named] if isinstance(named, str) and named else []
    found: list[Path] = []
    for name in dict.fromkeys(names):
        if name.startswith("-"):
            continue
        path = Path(name).expanduser()
        try:
            folder = Path(find(path if path.is_absolute() else cwd / path))
        except (NoJobError, OSError, ValueError):
            continue
        if folder not in found:
            found.append(folder)
    return found


def slim(value: object) -> object:
    """*value* with every long base64 string replaced by ``<N bytes of inline data>``."""
    if isinstance(value, dict):
        return {key: slim(item) for key, item in cast("dict[str, object]", value).items()}
    if isinstance(value, list):
        return [slim(item) for item in cast("list[object]", value)]
    if (
        isinstance(value, str)
        and len(value) > INLINE_DATA_CHARS
        and _BASE64.fullmatch(value[:INLINE_DATA_CHARS])
    ):
        return f"<{len(value) * 3 // 4} bytes of inline data>"
    return value
