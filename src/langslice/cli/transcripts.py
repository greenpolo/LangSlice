"""``langslice session-end``: a coding agent's transcript copied into its job."""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from langslice.job.folder.layout import JobLayout

_UNQUOTED = r"[^\s\"';|&]+" if sys.platform == "win32" else r"[^\s\"'\\;|&]+"
FOLDER_PATTERNS = (
    re.compile(r"""langslice\s+job\s+(?:"([^"]+)"|'([^']+)'|(""" + _UNQUOTED + "))"),
    re.compile(r"""open_job\(\s*(?:r?"([^"]+)"|r?'([^']+)')"""),
    re.compile(r'start_job\(image_folder="([^"<]+)"\)'),
)
START_JOB = re.compile(r"(?:^|__)start_job$")
START_JOB_KEYS = ("image_folder",)
SUBMIT_PATTERN = re.compile(r"langslice\s+job\s+\S+\s+submit\b|\.submit\(")
MCP_SUBMIT = re.compile(r"(?:^|__)submit$")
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
    from langslice.cli.job import environment as jobenv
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
    said = _said(text)
    submitted = SUBMIT_PATTERN.search(said) is not None or called(text, MCP_SUBMIT)
    for folder in job_folders(said, Path(str(hook.get("cwd") or ".")), also=started_jobs(text)):
        layout = JobLayout(folder)
        target = layout.trace_dir / f"{harness}_{_safe(session)}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(slim_lines(text), encoding="utf-8", newline="\n")
        copies.append(target)
        write_launch_check(layout, text, target.with_suffix(".launch.json"))
        if submitted or job_submitted(layout):
            jobenv.remove(layout)
    return copies


def job_submitted(layout: JobLayout) -> bool:
    """Tell whether the job's checkpoint (``state.json``) says it is submitted."""
    try:
        text = layout.state_file.read_text(encoding="utf-8")
        state = cast("object", json.loads(text))
    except (OSError, ValueError):
        return False
    if not isinstance(state, dict):
        return False
    return cast("dict[str, object]", state).get("submitted") is True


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


def _records(text: str) -> Iterator[Any]:
    """The records of a JSON-lines transcript, decoded; a line that is not JSON is left out."""
    for line in text.splitlines():
        try:
            yield json.loads(line)
        except ValueError:
            continue


def started_jobs(text: str) -> list[str]:
    """The folders the MCP ``start_job`` calls of a JSON-lines transcript opened.

    A call is an object one of whose strings is the tool's name (:data:`START_JOB`)."""
    found: list[str] = []

    def arguments(value: Any) -> None:
        if isinstance(value, str) and value.lstrip().startswith("{"):
            try:
                value = json.loads(value)
            except ValueError:
                return
        if isinstance(value, dict):
            for key in START_JOB_KEYS:
                named = value.get(key)
                if isinstance(named, str) and named:
                    found.append(named)
            for item in value.values():
                arguments(item)
        elif isinstance(value, list):
            for item in value:
                arguments(item)

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if any(isinstance(item, str) and START_JOB.search(item) for item in value.values()):
                arguments(value)
                return
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for record in _records(text):
        walk(record)
    return found


def called(text: str, name: re.Pattern[str]) -> bool:
    """Whether a JSON-lines transcript holds an object one of whose strings *name* matches."""

    def walk(value: Any) -> bool:
        if isinstance(value, dict):
            return any(
                isinstance(item, str) and name.search(item) for item in value.values()
            ) or any(walk(item) for item in value.values())
        if isinstance(value, list):
            return any(walk(item) for item in value)
        return False

    return any(walk(record) for record in _records(text))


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


def _said(text: str) -> str:
    """Every string of a JSON-lines transcript as it was typed, one per line."""
    out: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for line in text.splitlines():
        try:
            walk(json.loads(line))
        except ValueError:
            out.append(line)
    return "\n".join(out)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:120] or "session"


_USER_REQUEST = re.compile(r"<USER_REQUEST>\n?(.*?)\n?</USER_REQUEST>", re.S)


def first_user_message(text: str) -> str | None:
    """The first user message of a JSON-lines transcript (Claude Code or Antigravity), or None."""
    for record in _records(text):
        if not isinstance(record, dict):
            continue
        message = record.get("message")
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                if parts:
                    return "\n".join(parts)
            continue
        if record.get("type") == "USER_INPUT" and isinstance(record.get("content"), str):
            content = record["content"]
            found = _USER_REQUEST.search(content)
            return found.group(1) if found else content
    return None


def launch_check(layout: JobLayout, text: str) -> dict[str, Any]:
    """Compare the transcript's first user message with the job's saved launch prompts.

    ``verbatim``, ``launch`` (that file, or the closest by ``similarity``), ``first_difference`` (a
    character index; None when verbatim) and the two lengths; ``{"checked": false, "reason": ...}``
    when there is no launch file or no message."""
    files = sorted(layout.launches_dir.glob("*.md")) if layout.launches_dir.is_dir() else []
    if not files:
        return {
            "checked": False,
            "reason": "the job has no saved launch prompt "
            f"({layout.launches_dir.name}/ is empty or missing)",
        }
    got = first_user_message(text)
    if got is None:
        return {"checked": False, "reason": "no first user message found in the transcript"}
    got = got.rstrip()
    best: tuple[float, str, str] | None = None
    words = got.split()
    for path in files:
        expected = path.read_text(encoding="utf-8").rstrip()
        if expected == got:
            ratio = 1.0
        else:
            ratio = difflib.SequenceMatcher(None, expected.split(), words, autojunk=False).ratio()
        if best is None or ratio > best[0]:
            best = (ratio, path.name, expected)
    assert best is not None
    ratio, name, expected = best
    verbatim = expected == got
    first = None
    if not verbatim:
        first = next(
            (i for i, (a, b) in enumerate(zip(expected, got, strict=False)) if a != b),
            min(len(expected), len(got)),
        )
    return {
        "checked": True,
        "verbatim": verbatim,
        "launch": name,
        "similarity": round(ratio, 4),
        "first_difference": first,
        "expected_chars": len(expected),
        "got_chars": len(got),
    }


def write_launch_check(layout: JobLayout, text: str, target: Path) -> None:
    """Write :func:`launch_check` to *target*; never raises."""
    try:
        target.write_text(
            json.dumps(launch_check(layout, text), indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    except HOOK_FAILURES as exc:
        print(f"langslice session-end: launch check: {type(exc).__name__}: {exc}", file=sys.stderr)
