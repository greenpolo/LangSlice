"""``langslice session-end``: a coding agent's transcript copied into its job."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

_UNQUOTED = r"[^\s\"';|&]+" if sys.platform == "win32" else r"[^\s\"'\\;|&]+"
FOLDER_PATTERNS = (
    re.compile(r"""langslice\s+job\s+(?:"([^"]+)"|'([^']+)'|(""" + _UNQUOTED + "))"),
    re.compile(r"""open_job\(\s*(?:r?"([^"]+)"|r?'([^']+)')"""),
    re.compile(r'start_job\(image_folder="([^"<]+)"\)'),
)
START_JOB = re.compile(r"(?:^|__)start_job$")
START_JOB_KEYS = ("image_folder",)
NOT_FOLDERS = frozenset({"-h", "--help"})
INLINE_DATA_CHARS = 4096
_BASE64 = re.compile(r"[A-Za-z0-9+/=\s]+")

HOOK_FAILURES = (AttributeError, LookupError, OSError, TypeError, ValueError)


def add_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = subparsers.add_parser(
        "session-end",
        help="Copy a coding agent's transcript into the job folders it worked on "
        "(the hook the harness plugins run; reads the hook's JSON on stdin)",
    )
    p.add_argument(
        "--harness",
        required=True,
        choices=("claude-code", "antigravity"),
        help="The harness whose hook calls this",
    )


def run(args: argparse.Namespace) -> None:
    try:
        hook = json.loads(sys.stdin.read() or "{}")
        for folder in session_end(hook, args.harness):
            print(f"langslice: transcript copied to {folder}", file=sys.stderr)
    except HOOK_FAILURES as exc:
        print(f"langslice session-end: {type(exc).__name__}: {exc}", file=sys.stderr)
    print("{}")


def session_end(hook: dict[str, Any], harness: str) -> list[Path]:
    """Copy the hook's transcript into each job folder it names; the copies."""
    from langslice.job.folder.layout import JobLayout

    transcript = transcript_path(hook)
    if transcript is None or not transcript.is_file():
        return []
    text = transcript.read_text(encoding="utf-8", errors="replace")
    session = str(
        hook.get("agent_id")
        or hook.get("conversationId")
        or hook.get("session_id")
        or transcript.stem
    )
    copies = []
    said = "\n".join(_strings(text))
    for folder in job_folders(said, Path(str(hook.get("cwd") or ".")), also=started_jobs(text)):
        layout = JobLayout(folder)
        target = layout.trace_dir / f"{harness}_{_safe(session)}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(slim_lines(text), encoding="utf-8", newline="\n")
        copies.append(target)
    return copies


def transcript_path(hook: dict[str, Any]) -> Path | None:
    """The transcript of the agent whose session ended."""
    named = hook.get("agent_transcript_path") or hook.get("transcriptPath")
    if named:
        return Path(str(named)).expanduser()
    main, agent = hook.get("transcript_path"), hook.get("agent_id")
    if main and agent:
        main_path = Path(str(main)).expanduser()
        return main_path.with_suffix("") / "subagents" / f"agent-{agent}.jsonl"
    return Path(str(main)).expanduser() if main else None


def job_folders(text: str, cwd: Path, also: list[str] | tuple[str, ...] = ()) -> list[Path]:
    """The job folders *text* names, then those of *also*, each a job folder or the image folder
    beside one, in the order first named."""
    from langslice.job.folder.opening import NoJob, find

    names = [
        next(group for group in match.groups() if group is not None)
        for pattern in FOLDER_PATTERNS
        for match in pattern.finditer(text)
    ]
    found: list[Path] = []
    seen: set[str] = set()
    for name in [*names, *also]:
        if name in NOT_FOLDERS or name in seen or name.startswith("-"):
            continue
        seen.add(name)
        path = Path(name).expanduser()
        try:
            folder = Path(find(path if path.is_absolute() else cwd / path))
        except (NoJob, OSError, ValueError):
            continue
        if folder not in found:
            found.append(folder)
    return found


def _records(text: str) -> Iterator[object]:
    """The records of a JSON-lines transcript, decoded; a line that is not JSON is left out."""
    for line in text.splitlines():
        try:
            yield json.loads(line)
        except ValueError:
            continue


def _nested(value: object) -> Iterator[object]:
    """*value* and every value inside it, depth first; a string holding a JSON object is
    decoded and walked too (a tool call's arguments)."""
    yield value
    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            value = json.loads(value)
        except ValueError:
            return
        yield from _nested(value)
    elif isinstance(value, dict):
        for item in cast("dict[str, object]", value).values():
            yield from _nested(item)
    elif isinstance(value, list):
        for item in cast("list[object]", value):
            yield from _nested(item)


def _strings(text: str) -> Iterator[str]:
    """Every string of a JSON-lines transcript; a line that is not JSON as it is."""
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            yield line
            continue
        yield from (value for value in _nested(record) if isinstance(value, str))


def started_jobs(text: str) -> list[str]:
    """The folders the MCP ``start_job`` calls of a JSON-lines transcript opened.

    A call is an object one of whose strings is the tool's name (:data:`START_JOB`)."""
    calls = [
        cast("dict[str, object]", value)
        for record in _records(text)
        for value in _nested(record)
        if isinstance(value, dict)
        and any(
            isinstance(item, str) and START_JOB.search(item)
            for item in cast("dict[str, object]", value).values()
        )
    ]
    return [
        named
        for call in calls
        for value in _nested(call)
        if isinstance(value, dict)
        for key in START_JOB_KEYS
        if isinstance(named := cast("dict[str, object]", value).get(key), str) and named
    ]


def slim_lines(text: str) -> str:
    """The transcript, one JSON record per line, inline image data replaced by its size."""
    out = []
    for line in text.splitlines():
        try:
            out.append(json.dumps(slim(json.loads(line)), ensure_ascii=False))
        except ValueError:
            out.append(line)
    return "\n".join(out) + "\n"


def slim(value: Any) -> Any:
    """*value* with every long base64 string replaced by ``<N bytes of inline data>``."""
    if isinstance(value, dict):
        return {key: slim(item) for key, item in value.items()}
    if isinstance(value, list):
        return [slim(item) for item in value]
    if (
        isinstance(value, str)
        and len(value) > INLINE_DATA_CHARS
        and _BASE64.fullmatch(value[:INLINE_DATA_CHARS])
    ):
        return f"<{len(value) * 3 // 4} bytes of inline data>"
    return value


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:120] or "session"
